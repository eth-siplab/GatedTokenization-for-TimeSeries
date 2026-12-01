"""
Single-run training loop with DDP.
"""

import os
import csv
import json

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler

from gated_tokenization.tokenizers import MultitaperTokenizer

from .tokenizer_config import TOKENIZER_NAMING_VERSION
from .ddp_utils import (is_main, set_seed, allreduce_sum_,
                         move_batch_to_device)
from .data_utils import (prep_dataset, _infer_C_T_from_sample,
                          _norm_dataset_name, metric_mode)
from .model_factory import build_model, _count_params
from .evaluation import eval_cls_ddp, eval_multilabel_ddp


def _ckpt_path(run_dir, seed, td, patch):
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    return os.path.join(ckpt_dir, f"best_seed{seed}_td{td}_P{patch}.pt")


def _record_multitaper_gates(args, model, seed, target_domain, patch_size, run_dir):
    patch_embed = getattr(model, "transformer", None)
    patch_embed = getattr(patch_embed, "patch_to_embedding", None)
    if not isinstance(patch_embed, MultitaperTokenizer):
        return

    info = patch_embed.gate_summary()
    row = dict(seed=seed, target_domain=target_domain, stride=patch_size, **info)
    with open(os.path.join(run_dir, "gates.jsonl"), "a") as file:
        file.write(json.dumps(row) + "\n")
    if getattr(args, "_printed_multitaper_gates", False):
        return
    kernels = info["kernels"]
    dilations = info["dilations"]
    raw = info["raw_gates"]
    sigmoid = info["sigmoid_gates"]
    normalized = info["normalized_gates"]

    print("\n[multitaper] learned gate weights (printed once after best checkpoint reload)")
    print(f"[multitaper] seed={seed} target_domain={target_domain} patch_size={patch_size}")
    for k, d, r, s, n in zip(kernels, dilations, raw, sigmoid, normalized):
        print(
            f"[multitaper] kernel={k} dilation={d} "
            f"raw={r:.6f} sigmoid={s:.6f} normalized={n:.6f}"
        )
    args._printed_multitaper_gates = True


def train_one_run_ddp(args, seed, target_domain, patch_size,
                      rank, local_rank, world_size, device, run_dir):

    args.target_domain = target_domain
    args.cuda = device
    if getattr(args, "totem_per_seed", False):
        args.totem_seed = seed
    set_seed(seed)

    train_obj, val_obj, test_obj = prep_dataset(args)

    def _to_dataset(obj):
        if obj is None:
            return None
        if isinstance(obj, DataLoader):
            return obj.dataset
        if (isinstance(obj, (list, tuple)) and len(obj) > 0
                and isinstance(obj[0], DataLoader)):
            if len(obj) == 1:
                return obj[0].dataset
            return ConcatDataset([ldr.dataset for ldr in obj])
        return obj

    train_ds = _to_dataset(train_obj)
    val_ds = _to_dataset(val_obj)
    test_ds = _to_dataset(test_obj)

    if val_ds is None and getattr(args, "require_val", False):
        raise ValueError("This configuration requires a validation split for checkpoint selection.")
    if val_ds is None:
        if is_main(rank):
            print(f"[warn] val split is None; using test split as val.")
        val_ds = test_ds

    item0 = train_ds[0]
    sample0 = item0[0] if isinstance(item0, (tuple, list)) else item0
    C, T = _infer_C_T_from_sample(sample0)

    backbone_l = str(getattr(args, "backbone", "Transformer")).strip().lower()
    if backbone_l not in ("pathformer", "medformer", "itransformer", "mtst") and not (1 <= int(patch_size) <= T):
        raise ValueError(f"Invalid patch_size={patch_size} for T={T}")

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size,
                                       rank=rank, shuffle=True, seed=seed)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size,
                                     rank=rank, shuffle=False)
    test_sampler = DistributedSampler(test_ds, num_replicas=world_size,
                                      rank=rank, shuffle=False)

    kw = dict(num_workers=args.num_workers, pin_memory=True,
              persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              sampler=train_sampler, **kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            sampler=val_sampler, **kw)
    test_loader = DataLoader(test_ds, batch_size=args.test_batch_size,
                             sampler=test_sampler, **kw)

    # The tokenizer checkpoint is shared across ranks. Let rank zero create it.
    if backbone_l == "totem" and not is_main(rank):
        dist.barrier()
    base = build_model(args=args, C=C, T=T, patch_size=patch_size,
                       device=device, local_rank=local_rank,
                       totem_splits=(train_ds, val_ds) if getattr(args, "totem_per_seed", False) else None)
    if backbone_l == "totem" and is_main(rank):
        dist.barrier()

    if is_main(rank) and not getattr(args, "_printed_param_count", False):
        total, trainable = _count_params(base)
        print(f"[model] backbone={args.backbone} "
              f"params_total={total:,} params_trainable={trainable:,} "
              f"(C={C}, T={T}, n_class={args.n_class})")
        args._printed_param_count = True

    tokenizer_l = str(getattr(args, "tokenizer", "normal")).strip().lower()

    ddp = torch.nn.parallel.DistributedDataParallel(
        base, device_ids=[local_rank], output_device=local_rank,
        find_unused_parameters=(
            (backbone_l == "pathformer") or
            (backbone_l == "kairos") or
            (backbone_l == "perimidformer") or
            (backbone_l == "transformer" and tokenizer_l == "fft_moe") or
            (backbone_l == "cwttoken") or
            (backbone_l == "totem")
        ),
    )

    opt = torch.optim.AdamW(ddp.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    mode = metric_mode(args.dataset)
    if mode == "ml" and args.monitor == "rmse":
        raise ValueError("For PTB-XL (multi-label), use --monitor loss")

    if mode == "ml":
        criterion = nn.BCEWithLogitsLoss()
        eval_fn = eval_multilabel_ddp
    else:
        criterion = nn.CrossEntropyLoss()
        eval_fn = eval_cls_ddp

    score_key = "rmse" if args.monitor == "rmse" else "loss"
    best_score = float("inf")
    ckpt_path = _ckpt_path(run_dir, seed, target_domain, patch_size)
    best_epoch = 0
    bad_epochs = 0

    for ep in range(1, args.epochs + 1):
        train_sampler.set_epoch(ep)
        ddp.train()
        loss_sum = torch.zeros((), device=device)
        count_sum = torch.zeros((), device=device)

        for batch in train_loader:
            sample = move_batch_to_device(batch[0], device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp):
                out = ddp(sample)
                if isinstance(out, (tuple, list)):
                    logits = out[0]
                    aux_loss = out[2] if len(out) >= 3 else 0.0
                else:
                    logits = out
                    aux_loss = 0.0

                if mode == "ml":
                    target = batch[1].to(device, non_blocking=True).float()
                    main_loss = criterion(logits, target)
                    n_b = int(target.shape[0])
                else:
                    target = batch[1].to(device, non_blocking=True).long().view(-1)
                    main_loss = criterion(logits, target)
                    n_b = int(target.numel())

                if torch.is_tensor(aux_loss):
                    aux_loss = torch.nan_to_num(aux_loss, nan=0.0)
                else:
                    aux_loss = torch.tensor(float(aux_loss), device=device)

                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite logits in training step.")

                loss = main_loss + (args.pathformer_aux_weight * aux_loss)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            loss_sum += loss.detach() * n_b
            count_sum += n_b

        allreduce_sum_(loss_sum)
        allreduce_sum_(count_sum)

        val_m = eval_fn(ddp, val_loader, device, amp=args.amp, criterion=criterion)
        score = float(val_m[score_key])
        improved = score < (best_score - args.min_delta)

        if improved:
            best_score = score
            best_epoch = ep
            bad_epochs = 0
            if is_main(rank):
                saved_args = {key: value for key, value in vars(args).items() if key != "config"}
                saved_args["tokenizer_naming_version"] = TOKENIZER_NAMING_VERSION
                torch.save({
                    "state_dict": ddp.module.state_dict(),
                    "seed": seed, "target_domain": target_domain,
                    "patch_size": patch_size, "T": T, "C": C,
                    "best_epoch": best_epoch, "best_val_score": best_score,
                    "monitor": args.monitor, "args": saved_args,
                }, ckpt_path)
        else:
            bad_epochs += 1

        if bad_epochs >= args.patience:
            break

    # Load best checkpoint and broadcast
    if is_main(rank) and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ddp.module.load_state_dict(ckpt["state_dict"], strict=True)

    dist.barrier()
    for p in ddp.module.parameters():
        dist.broadcast(p.data, src=0)

    val_best = eval_fn(ddp, val_loader, device, amp=args.amp, criterion=criterion)
    test_m = eval_fn(ddp, test_loader, device, amp=args.amp, criterion=criterion)

    if is_main(rank):
        _record_multitaper_gates(
            args=args,
            model=ddp.module,
            seed=seed,
            target_domain=target_domain,
            patch_size=patch_size,
            run_dir=run_dir,
        )
        _write_result_row(args, run_dir, seed, target_domain, patch_size,
                          T, best_epoch, best_score, mode, val_best, test_m,
                          ckpt_path)

    return test_m


def _write_result_row(args, run_dir, seed, target_domain, patch_size,
                      T, best_epoch, best_score, mode, val_best, test_m,
                      ckpt_path):
    row = {
        "dataset": _norm_dataset_name(args.dataset),
        "seed": seed, "target_domain": str(target_domain),
        "patch_size": patch_size, "T": T,
        "best_epoch": best_epoch,
        "monitor": args.monitor, "best_val_score": best_score,
        "n_class": args.n_class, "backbone": args.backbone,
        "dim": args.dim, "depth": args.depth, "heads": args.heads,
        "mlp_dim": args.mlp_dim, "dropout": args.dropout,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "epochs_max": args.epochs, "patience": args.patience,
        "min_delta": args.min_delta, "batch_size": args.batch_size,
        "ckpt_path": ckpt_path,
    }

    backbone_l = str(getattr(args, "backbone", "Transformer")).strip().lower()
    if backbone_l == "pathformer":
        row["pathformer_expert_patches"] = getattr(args, "pathformer_expert_patches", "8,6,4,2")
        row["pathformer_k"] = int(getattr(args, "pathformer_k", 0) or 0)
    if backbone_l == "medformer":
        row["medformer_patch_len_list"] = getattr(args, "medformer_patch_len_list", "2,4,8")
        row["medformer_single_channel"] = bool(getattr(args, "medformer_single_channel", False))
        row["medformer_no_inter_attn"] = bool(getattr(args, "medformer_no_inter_attn", False))
    if backbone_l == "mtst":
        row["mtst_patch_len_ls"] = getattr(args, "mtst_patch_len_ls", "")
        row["mtst_stride_ls"] = getattr(args, "mtst_stride_ls", "")
        row["mtst_pool_mode"] = getattr(args, "mtst_pool_mode", "mean")

    if mode == "cls":
        row.update({
            "val_acc": val_best["acc"], "val_f1": val_best["f1_macro"],
            "val_wf1": val_best["f1_weighted"],
            "test_acc": test_m["acc"], "test_f1": test_m["f1_macro"],
            "test_wf1": test_m["f1_weighted"],
        })
    elif mode == "sleep_cls":
        row.update({
            "val_kappa": val_best["kappa"], "val_f1": val_best["f1_macro"],
            "val_wf1": val_best["f1_weighted"],
            "test_kappa": test_m["kappa"], "test_f1": test_m["f1_macro"],
            "test_wf1": test_m["f1_weighted"],
        })
    elif mode == "ml":
        row.update({
            "val_auroc": val_best["auroc_macro"], "val_f1": val_best["f1_macro"],
            "val_acc": val_best["acc"],
            "test_auroc": test_m["auroc_macro"], "test_f1": test_m["f1_macro"],
            "test_acc": test_m["acc"],
        })
    else:
        row.update({
            "val_mae": val_best["mae"], "val_rmse": val_best["rmse"],
            "val_r": val_best["r"],
            "test_mae": test_m["mae"], "test_rmse": test_m["rmse"],
            "test_r": test_m["r"],
        })

    out_csv = os.path.join(run_dir, "results.csv")
    write_header = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
