import argparse
import os
import math
import time
import json
import csv
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

# ----------------------------
# DDP init / cleanup
# ----------------------------
def ddp_setup():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    return rank, local_rank, world_size, device

def ddp_cleanup():
    dist.destroy_process_group()

def is_main(rank):
    return rank == 0

# ----------------------------
# Repro (keep fast)
# ----------------------------
def set_seed(seed, deterministic=False):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True

#
MODEL_SPECS = {
    "small":  dict(dim=96,  depth=3, heads=2, mlp_dim=192, dropout=0.1),
    "medium": dict(dim=128, depth=4, heads=4, mlp_dim=256, dropout=0.1),
    "large":  dict(dim=192, depth=6, heads=6, mlp_dim=384, dropout=0.1),
}
#

# ----------------------------
# Run dir + CSV (rank0 only)
# ----------------------------
def make_run_dir(root="runs", tag="ddp_patch_suite"):
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = os.path.join(root, f"{ts}_{tag}")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "confusions"), exist_ok=True)
    return run_dir

def csv_writer(path, fieldnames):
    f = open(path, "w", newline="")
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    f.flush()
    return f, w

# ----------------------------
# Vectorized synthetic data (CPU)
# ----------------------------
def _awgn(x, snr_db):
    if snr_db is None:
        return x
    sig_pow = x.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-12)
    snr = 10 ** (snr_db / 10.0)
    noise_pow = sig_pow / snr
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype) * noise_pow.sqrt()
    return x + noise

def _burst_noise_additive(x, snr_db, g, p_burst=0.35, n_bursts=2, len_min=8, len_max=64):
    """
    Non-stationary, bursty additive noise made of square/triangle pulses at random locations.
    Scales noise power to match the requested SNR (on average per sample).

    x: (N,T) float tensor (CPU)
    """
    if snr_db is None:
        return x

    N, T = x.shape
    device = x.device
    dtype = x.dtype

    sig_pow = x.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-12)  # (N,1)
    snr = 10 ** (snr_db / 10.0)
    target_noise_pow = (sig_pow / snr).clamp_min(1e-12)            # (N,1)

    # Baseline low-amplitude Gaussian (keeps gradients sane even if no bursts)
    base = torch.randn((N, T), generator=g, device=device, dtype=dtype)

    # Build burst shapes (vectorized over N and n_bursts)
    t = torch.arange(T, device=device).view(1, 1, T)               # (1,1,T)

    starts = torch.randint(0, max(1, T - 1), (N, n_bursts), generator=g, device=device)
    lens = torch.randint(len_min, len_max + 1, (N, n_bursts), generator=g, device=device).clamp_max(T)
    ends = (starts + lens).clamp_max(T)

    # Whether each burst is active for each sample
    active = (torch.rand((N, n_bursts), generator=g, device=device) < p_burst).float()  # (N,B)

    # Square mask: 1 inside [start,end)
    in_win = ((t >= starts.unsqueeze(-1)) & (t < ends.unsqueeze(-1))).float()           # (N,B,T)

    # Triangle shape inside the same window
    # r in [0,1], triangle = 1 - |2r - 1|
    denom = lens.unsqueeze(-1).clamp_min(1).float()                                      # (N,B,1)
    r = ((t - starts.unsqueeze(-1)).float() / denom).clamp(0.0, 1.0)                     # (N,B,T)
    tri = (1.0 - (2.0 * r - 1.0).abs()) * in_win

    # Randomly pick square vs triangle per burst
    use_tri = (torch.rand((N, n_bursts), generator=g, device=device) < 0.5).float()      # (N,B)
    shape = (use_tri.unsqueeze(-1) * tri) + ((1.0 - use_tri).unsqueeze(-1) * in_win)     # (N,B,T)

    # Random signs and amplitudes
    sign = torch.where(
        torch.rand((N, n_bursts), generator=g, device=device) < 0.5,
        torch.tensor(-1.0, device=device, dtype=dtype),
        torch.tensor(1.0, device=device, dtype=dtype),
    )  # (N,B)
    amp = (0.5 + 1.5 * torch.rand((N, n_bursts), generator=g, device=device)).to(dtype)  # (N,B)

    burst = (active * sign * amp).unsqueeze(-1) * shape                                  # (N,B,T)
    burst = burst.sum(dim=1)                                                             # (N,T)

    noise = 0.25 * base + burst                                                           # mix baseline + bursts

    # Scale per-sample to match desired average noise power
    cur_pow = noise.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-12)                     # (N,1)
    scale = (target_noise_pow / cur_pow).sqrt()
    noise = noise * scale

    return x + noise

def make_variant_data(variant, N, T, fs, n_classes, seed, snr_db=10.0,
                      f_min=2.0, f_max=34.0, fixed_f=10.0, waveform_f=8.0):
    """
    variant 1: FreqBands + AWGN (stationary)
    variant 2: PhaseBins + AWGN (stationary)
    variant 3: Waveforms + AWGN (stationary)
    variant 4: FreqBands + bursty non-stationary noise (square/triangle bursts)
    """
    device = torch.device("cpu")
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    t = (torch.arange(T, device=device).float() / float(fs))[None, :]  # (1,T)

    y = torch.randint(0, n_classes, (N,), generator=g, device=device, dtype=torch.long)
    A = (0.8 + 0.4 * torch.rand(N, generator=g, device=device)).float()
    phi = (2 * math.pi * torch.rand(N, generator=g, device=device)).float()

    if variant == 1 or variant == 4:
        edges = torch.linspace(f_min, f_max, n_classes + 1, device=device)
        f0 = edges[y]
        f1 = edges[y + 1]
        f = f0 + (f1 - f0) * torch.rand(N, generator=g, device=device)
        w = 2 * math.pi * f[:, None] * t + phi[:, None]
        x = A[:, None] * torch.sin(w)

    elif variant == 2:
        bin0 = (2 * math.pi) * (y.float() / n_classes)
        bin1 = (2 * math.pi) * ((y.float() + 1) / n_classes)
        phi2 = bin0 + (bin1 - bin0) * torch.rand(N, generator=g, device=device)
        w = 2 * math.pi * float(fixed_f) * t + phi2[:, None]
        x = A[:, None] * torch.sin(w)

    elif variant == 3:
        f = float(waveform_f)
        w = 2 * math.pi * f * t + phi[:, None]  # (N,T)

        x = torch.empty((N, T), device=device, dtype=torch.float32)

        m = (y == 0)
        if m.any():
            x[m] = torch.sin(w[m])

        m = (y == 1)
        if m.any():
            x[m] = torch.sign(torch.sin(w[m]))

        m = (y == 2)
        if m.any():
            frac = (w[m] / (2 * math.pi)) % 1.0
            x[m] = 2.0 * frac - 1.0

        m = (y == 3)
        if m.any():
            frac = (w[m] / (2 * math.pi)) % 1.0
            x[m] = 2.0 * torch.abs(2.0 * frac - 1.0) - 1.0

        m = (y == 4)
        if m.any():
            frac = (w[m] / (2 * math.pi)) % 1.0
            x[m] = torch.where(frac < 0.1, torch.ones_like(frac), -torch.ones_like(frac))

        x = A[:, None] * x

    else:
        raise ValueError("variant must be 1,2,3,4")

    # Noise injection
    if variant == 4:
        x = _burst_noise_additive(x, snr_db=snr_db, g=g)
    else:
        x = _awgn(x, snr_db)

    x = x.float().unsqueeze(1)  # (N,1,T)
    return x, y

# def make_splits_vectorized(variant, T, fs, n_classes, seed,
#                            n_train=20000, n_val=4000, n_test=4000,
#                            snr_db=10.0, **kwargs):
#     # Same seeds on all ranks => identical tensors => no leakage
#     xtr, ytr = make_variant_data(variant, n_train, T, fs, n_classes, seed+1, snr_db=snr_db, **kwargs)
#     xva, yva = make_variant_data(variant, n_val,   T, fs, n_classes, seed+2, snr_db=snr_db, **kwargs)
#     xte, yte = make_variant_data(variant, n_test,  T, fs, n_classes, seed+3, snr_db=snr_db, **kwargs)
#     return (xtr, ytr), (xva, yva), (xte, yte)

def make_splits_vectorized(variant, T, fs, n_classes, seed,
                           n_train=20000, n_val=4000, n_test=4000,
                           snr_db=10.0,
                           waveform_f_test=None,  
                           **kwargs):

    # Train/val use kwargs (waveform_f=...)
    xtr, ytr = make_variant_data(variant, n_train, T, fs, n_classes, seed+1, snr_db=snr_db, **kwargs)
    xva, yva = make_variant_data(variant, n_val,   T, fs, n_classes, seed+2, snr_db=snr_db, **kwargs)

    # Test may override waveform frequency for variant 3
    test_kwargs = dict(kwargs)
    if variant == 3 and (waveform_f_test is not None):
        test_kwargs["waveform_f"] = float(waveform_f_test)

    xte, yte = make_variant_data(variant, n_test,  T, fs, n_classes, seed+3, snr_db=snr_db, **test_kwargs)
    return (xtr, ytr), (xva, yva), (xte, yte)


# ----------------------------
# Distributed metrics: confusion + ECE bins (all-reduce)
# ----------------------------
@torch.no_grad()
def allreduce_(t):
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t

@torch.no_grad()
def compute_from_cm(cm):
    cm = cm.float()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp

    acc = tp.sum() / cm.sum().clamp_min(1.0)
    recall = tp / cm.sum(1).clamp_min(1.0)
    bal_acc = recall.mean()

    f1 = (2 * tp) / (2 * tp + fp + fn).clamp_min(1e-12)
    macro_f1 = f1.mean()

    cm_norm = cm / cm.sum(1, keepdim=True).clamp_min(1.0)
    return acc.item(), bal_acc.item(), macro_f1.item(), recall.cpu().tolist(), cm_norm.cpu()

@torch.no_grad()
def eval_metrics_ddp(model, loader, n_classes, device, n_bins=15, amp=True):
    model.eval()

    total_loss = torch.zeros((), device=device)
    total_count = torch.zeros((), device=device)

    cm = torch.zeros((n_classes, n_classes), device=device)
    conf_sum = torch.zeros((), device=device)
    ent_sum = torch.zeros((), device=device)

    bin_count = torch.zeros((n_bins,), device=device)
    bin_conf  = torch.zeros((n_bins,), device=device)
    bin_acc   = torch.zeros((n_bins,), device=device)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
            probs = logits.softmax(dim=1)

        total_loss += loss
        total_count += y.numel()

        pred = probs.argmax(dim=1)

        # cm
        idx = (y * n_classes + pred).long()
        cm += torch.bincount(idx, minlength=n_classes*n_classes).view(n_classes, n_classes)

        conf, _ = probs.max(dim=1)
        conf_sum += conf.sum()

        ent = (-probs * probs.clamp_min(1e-12).log()).sum(dim=1)
        ent_sum += ent.sum()

        b = torch.clamp((conf * n_bins).long(), 0, n_bins - 1)
        correct = (pred == y).float()
        for i in range(n_bins):
            m = (b == i)
            if m.any():
                bin_count[i] += m.sum()
                bin_conf[i]  += conf[m].sum()
                bin_acc[i]   += correct[m].sum()

    # reduce
    allreduce_(total_loss)
    allreduce_(total_count)
    allreduce_(cm)
    allreduce_(conf_sum)
    allreduce_(ent_sum)
    allreduce_(bin_count)
    allreduce_(bin_conf)
    allreduce_(bin_acc)

    loss_mean = (total_loss / total_count.clamp_min(1.0)).item()
    conf_mean = (conf_sum / total_count.clamp_min(1.0)).item()
    entropy_mean = (ent_sum / total_count.clamp_min(1.0)).item()

    ece = 0.0
    for i in range(n_bins):
        if bin_count[i].item() > 0:
            avg_conf = (bin_conf[i] / bin_count[i]).item()
            avg_acc = (bin_acc[i] / bin_count[i]).item()
            w = (bin_count[i] / total_count).item()
            ece += abs(avg_conf - avg_acc) * w

    acc, bal_acc, macro_f1, per_class_acc, cm_norm = compute_from_cm(cm)

    return {
        "loss": loss_mean,
        "acc": acc,
        "bal_acc": bal_acc,
        "macro_f1": macro_f1,
        "conf_mean": conf_mean,
        "entropy": entropy_mean,
        "ece": ece,
        "per_class_acc": per_class_acc,
        "cm_norm": cm_norm,
    }

# ----------------------------
# Train one setting (DDP + AMP)
# ----------------------------
def train_one_setting_ddp(
    Transformer_cls,
    variant,
    exp,
    base_fs,
    T_seconds,
    patch_size,
    model_size="medium",
    dim=128,
    depth=4,
    heads=4,
    mlp_dim=256,
    dropout=0.1,
    n_classes=8,
    snr_db=10.0,
    batch_size=256,
    epochs=10,
    lr=3e-4,
    weight_decay=1e-2,
    seed=0,
    device=None,
    rank=0,
    world_size=1,
    run_dir=None,
    epoch_writer=None,
    final_writer=None,
    num_workers=4,
    amp=True,
    dim_override=None,  
    waveform_f_test=None,    
    mlp_ratio=2.0,             
    **variant_kwargs
):
    if exp == "A":
        fs = base_fs
        T = int(round(T_seconds * fs))
        P = patch_size
    elif exp == "B":
        fs = 2 * base_fs
        T = int(round(T_seconds * fs))
        P = 2 * patch_size
    else:
        raise ValueError("exp must be 'A' or 'B'")

    # (xtr, ytr), (xva, yva), (xte, yte) = make_splits_vectorized(
    #     variant=variant, T=T, fs=fs, n_classes=n_classes, seed=seed,
    #     snr_db=snr_db, **variant_kwargs
    # )
    (xtr, ytr), (xva, yva), (xte, yte) = make_splits_vectorized(
    variant=variant, T=T, fs=fs, n_classes=n_classes, seed=seed,
    snr_db=snr_db,
    waveform_f_test=waveform_f_test,   # NEW
    **variant_kwargs
    )

    train_ds = TensorDataset(xtr, ytr)
    val_ds   = TensorDataset(xva, yva)
    test_ds  = TensorDataset(xte, yte)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
    val_sampler   = DistributedSampler(val_ds,   num_replicas=world_size, rank=rank, shuffle=False)
    test_sampler  = DistributedSampler(test_ds,  num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=train_sampler,
        num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0)
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, sampler=val_sampler,
        num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0)
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, sampler=test_sampler,
        num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0)
    )

    spec = MODEL_SPECS.get(model_size)
    if spec is None:
        raise ValueError(f"Unknown model_size={model_size}. Use one of {list(MODEL_SPECS.keys())}")

    # Defaults from model_size spec
    depth = spec["depth"]
    heads = spec["heads"]
    dropout = spec["dropout"]

    # NEW: allow overriding transformer width (dim). If overridden, scale MLP width by ratio.
    if dim_override is None:
        dim = spec["dim"]
        mlp_dim = spec["mlp_dim"]
    else:
        dim = int(dim_override)
        if dim % int(heads) != 0:
            raise ValueError(f"dim_override={dim} must be divisible by heads={heads}")
        mlp_dim = int(round(float(mlp_ratio) * dim))

    base = Transformer_cls(
        n_channels=1,
        len_sw=T,
        n_classes=n_classes,
        dim=dim,
        depth=depth,
        heads=heads,
        mlp_dim=mlp_dim,
        dropout=dropout,
        backbone=False,
        patch_size=P,
        tokenizer="normal"
    ).to(device)

    model = torch.nn.parallel.DistributedDataParallel(base, device_ids=[device.index], output_device=device.index)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    class _EvalWrapper(nn.Module):
        def __init__(self, ddp_model):
            super().__init__()
            self.ddp_model = ddp_model
        def forward(self, x):
            logits, _ = self.ddp_model(x)
            return logits

    best_val_acc = -1.0
    best_state = None
    best_epoch = -1

    for ep in range(1, epochs + 1):
        train_sampler.set_epoch(ep)
        t0 = time.time()
        model.train()

        sum_loss = torch.zeros((), device=device)
        sum_correct = torch.zeros((), device=device)
        sum_count = torch.zeros((), device=device)

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                logits, _ = model(x)
                loss = F.cross_entropy(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            sum_loss += loss.detach() * y.numel()
            sum_correct += (logits.detach().argmax(1) == y).sum()
            sum_count += y.numel()

        allreduce_(sum_loss)
        allreduce_(sum_correct)
        allreduce_(sum_count)

        train_loss = (sum_loss / sum_count.clamp_min(1.0)).item()
        train_acc = (sum_correct / sum_count.clamp_min(1.0)).item()

        val_m = eval_metrics_ddp(_EvalWrapper(model), val_loader, n_classes, device, amp=amp)
        elapsed = time.time() - t0

        if val_m["acc"] > best_val_acc:
            best_val_acc = val_m["acc"]
            best_epoch = ep
            if is_main(rank):
                best_state = {k: v.detach().cpu().clone() for k, v in model.module.state_dict().items()}

        if is_main(rank) and epoch_writer is not None:
            epoch_writer.writerow({
                "seed": seed, "variant": variant, "exp": exp, "fs": fs, "T": T, "P": P,
                "model_size": model_size, "dim": dim, "depth": depth, "heads": heads, "mlp_dim": mlp_dim, "dropout": dropout,
                "n_classes": n_classes, "snr_db": snr_db,
                "epoch": ep, "time_sec": elapsed,
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_m["loss"], "val_acc": val_m["acc"],
                "val_bal_acc": val_m["bal_acc"], "val_macro_f1": val_m["macro_f1"],
                "val_conf_mean": val_m["conf_mean"], "val_entropy": val_m["entropy"], "val_ece": val_m["ece"],
                "val_per_class_acc": json.dumps(val_m["per_class_acc"]),
                "val_cm_norm": json.dumps(val_m["cm_norm"].tolist()),
            })

    if is_main(rank) and best_state is not None:
        model.module.load_state_dict(best_state, strict=True)
    for p in model.module.parameters():
        dist.broadcast(p.data, src=0)

    test_m = eval_metrics_ddp(_EvalWrapper(model), test_loader, n_classes, device, amp=amp)

    if is_main(rank):
        if run_dir is not None:
            # NEW: include dim in filename to avoid collisions across dim sweeps
            cm_path = os.path.join(
                run_dir, "confusions",
                f"cm_var{variant}_exp{exp}_P{P}_K{n_classes}_snr{snr_db}_dim{dim}_seed{seed}.npy"
            )
            np.save(cm_path, test_m["cm_norm"].numpy())

        if final_writer is not None:
            final_writer.writerow({
                "seed": seed, "variant": variant, "exp": exp, "fs": fs, "T": T, "P": P,
                "model_size": model_size, "dim": dim, "depth": depth, "heads": heads, "mlp_dim": mlp_dim, "dropout": dropout,
                "n_classes": n_classes, "snr_db": snr_db,
                "best_epoch": best_epoch, "best_val_acc": best_val_acc,
                "test_loss": test_m["loss"], "test_acc": test_m["acc"],
                "test_bal_acc": test_m["bal_acc"], "test_macro_f1": test_m["macro_f1"],
                "test_conf_mean": test_m["conf_mean"], "test_entropy": test_m["entropy"], "test_ece": test_m["ece"],
                "test_per_class_acc": json.dumps(test_m["per_class_acc"]),
                "test_cm_norm": json.dumps(test_m["cm_norm"].tolist()),
            })

    return {
        "variant": variant, "exp": exp, "fs": fs, "T": T, "P": P,
        "n_classes": n_classes, "snr_db": snr_db,
        "model_size": model_size, "dim": dim, "depth": depth, "heads": heads, "mlp_dim": mlp_dim, "dropout": dropout,
        "best_epoch": best_epoch, "best_val_acc": best_val_acc,
        "test_acc": test_m["acc"], "test_loss": test_m["loss"],
    }

def run_suite_ddp(
    Transformer_cls,
    base_fs=128,
    T_seconds=8.0,
    seed=0,
    out_root="runs",
    epochs=10,
    batch_size=256,
    num_workers=4,
    amp=True,
    model_sizes=("small", "medium", "large"),
    dim_values=(12, 18),
    variants=(1, 3),
    class_counts=(32, 64),
    patch_sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
    snr_list=(10.0, 5.0, 0.0, -5.0, -10.0),
    split_sizes=(20000, 4000, 4000),
):
    rank, local_rank, world_size, device = ddp_setup()
    set_seed(seed, deterministic=False)

    run_dir = None
    epoch_f = final_f = None
    epoch_w = final_w = None

    if is_main(rank):
        run_dir = make_run_dir(root=out_root, tag=f"ddp_patch_{world_size}gpus_sizesweep")

        epoch_fields = [
            "seed","variant","exp","fs","T","P",
            "model_size","dim","depth","heads","mlp_dim","dropout",
            "n_classes","snr_db","epoch","time_sec",
            "train_loss","train_acc",
            "val_loss","val_acc","val_bal_acc","val_macro_f1",
            "val_conf_mean","val_entropy","val_ece",
            "val_per_class_acc","val_cm_norm"
        ]
        final_fields = [
            "seed","variant","exp","fs","T","P",
            "model_size","dim","depth","heads","mlp_dim","dropout",
            "n_classes","snr_db","best_epoch","best_val_acc",
            "test_loss","test_acc","test_bal_acc","test_macro_f1",
            "test_conf_mean","test_entropy","test_ece",
            "test_per_class_acc","test_cm_norm"
        ]

        epoch_f, epoch_w = csv_writer(os.path.join(run_dir, "epochs.csv"), epoch_fields)
        final_f, final_w = csv_writer(os.path.join(run_dir, "final.csv"), final_fields)

    dist.barrier()

    wf_test = None
    results = []
    try:
        for model_size in model_sizes:
            bs = batch_size
            if model_size == "large":
                bs = max(64, batch_size // 2)

            for variant in variants:
                if variant in (1, 2, 4):
                    n_classes_list = class_counts
                    wf_test = 8.0
                else:
                    n_classes_list = [5]
                    wf_test = 8.0  # For variant 3 (waveforms), also sweep test waveform frequency to check generalization

                for n_classes in n_classes_list:
                    for snr_db in snr_list:
                        for P in patch_sizes:
                            for dim_override in dim_values:   # NEW sweep
                                rA = train_one_setting_ddp(
                                    Transformer_cls=Transformer_cls,
                                    variant=variant,
                                    exp="A",
                                    base_fs=base_fs,
                                    T_seconds=T_seconds,
                                    patch_size=P,
                                    model_size=model_size,
                                    n_classes=n_classes,
                                    snr_db=snr_db,
                                    epochs=epochs,
                                    batch_size=bs,
                                    seed=seed,
                                    device=device,
                                    rank=rank,
                                    world_size=world_size,
                                    run_dir=run_dir,
                                    epoch_writer=epoch_w,
                                    final_writer=final_w,
                                    num_workers=num_workers,
                                    n_train=split_sizes[0], n_val=split_sizes[1], n_test=split_sizes[2],
                                    amp=amp,
                                    dim_override=dim_override,   # NEW
                                    f_min=2.0, f_max=34.0,
                                    fixed_f=10.0,
                                    waveform_f=8.0,
                                    waveform_f_test=wf_test,
                                )
                                if is_main(rank):
                                    epoch_f.flush(); final_f.flush()
                                results.append(rA)

                                rB = train_one_setting_ddp(
                                    Transformer_cls=Transformer_cls,
                                    variant=variant,
                                    exp="B",
                                    base_fs=base_fs,
                                    T_seconds=T_seconds,
                                    patch_size=P,
                                    model_size=model_size,
                                    n_classes=n_classes,
                                    snr_db=snr_db,
                                    epochs=epochs,
                                    batch_size=bs,
                                    seed=seed,
                                    device=device,
                                    rank=rank,
                                    world_size=world_size,
                                    run_dir=run_dir,
                                    epoch_writer=epoch_w,
                                    final_writer=final_w,
                                    num_workers=num_workers,
                                    n_train=split_sizes[0], n_val=split_sizes[1], n_test=split_sizes[2],
                                    amp=amp,
                                    dim_override=dim_override,   # NEW
                                    f_min=2.0, f_max=34.0,
                                    fixed_f=10.0,
                                    waveform_f=8.0,
                                )
                                if is_main(rank):
                                    epoch_f.flush(); final_f.flush()
                                results.append(rB)

    finally:
        if is_main(rank):
            epoch_f.close()
            final_f.close()

    if is_main(rank):
        print("Saved run to:", run_dir)

    ddp_cleanup()
    return results

def main():
    from .models.backbones import Transformer

    parser = argparse.ArgumentParser(description="Run synthetic token-length experiments")
    parser.add_argument("--profile", choices=["paper", "archived-small-width", "smoke"], default="paper")
    parser.add_argument("--out-root", default="runs/synthetic")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    settings = {
        "paper": dict(variants=(1, 2, 3, 4), class_counts=(64,), dim_values=(None,), batch_size=2048),
        "archived-small-width": dict(batch_size=256),
        "smoke": dict(variants=(1,), class_counts=(4,), model_sizes=("small",), dim_values=(12,),
                      patch_sizes=(16,), snr_list=(10,), batch_size=8, epochs=1, split_sizes=(32, 16, 16)),
    }
    run_suite_ddp(Transformer_cls=Transformer, out_root=args.out_root,
                  num_workers=args.num_workers, **settings[args.profile])


if __name__ == "__main__":
    main()
