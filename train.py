"""
Entry point — parses args, sets up DDP, orchestrates the sweep.
"""

import os
import json
import time
import argparse
from pathlib import Path

import torch
import torch.distributed as dist

from runner.ddp_utils import ddp_setup, ddp_cleanup, is_main, set_seed
from runner.data_utils import (
    set_domains,
    resolve_n_class,
)
from runner.tokenizer_config import (
    TOKENIZER_NAMING_VERSION,
    canonical_method_name,
    canonical_tokenizer_name,
    migrate_run_names,
)
from runner.training import train_one_run_ddp
from runner.evaluation import summarize_csv


def parse_args():
    preset_parser = argparse.ArgumentParser(add_help=False)
    preset_parser.add_argument("--config", type=Path, help="Load a JSON argument file from a previous run")
    preset_parser.add_argument("--preset", choices=["paper"], help="Use the paper settings in configs/paper.json")
    selected, _ = preset_parser.parse_known_args()
    p = argparse.ArgumentParser(parents=[preset_parser])

    # ── dataset / task ──
    p.add_argument("--dataset", type=str, default="ieee_small",
                   choices=["ieee_small", "ieee_big", "dalia", "ucihar", "hhar",
                            "usc", "bidmc", "wildppg", "ptbxl", "cinc2017", "sleep",
                            "chapman", "clemson"])
    p.add_argument("--cases", type=str, default="subject_val",
                   choices=["subject_val", "subject_large", "subject"])
    p.add_argument("--backbone", type=str, default="Transformer",
                   choices=["Transformer", "PathFormer", "MedFormer", "totem",
                            "ScaleFormer", "PerimidFormer", "kairos", "MTST"])
    p.add_argument("--tokenizer", type=canonical_tokenizer_name, default="normal",
                   choices=["normal", "overlap_linear", "multitaper", "legacy_time_mixing",
                            "multilinear", "kernel", "fft_moe"])

    p.add_argument("--method", type=canonical_method_name, default="multitaper",
                   choices=["multitaper", "linear", "overlap", "equal-gates",
                   "same-kernel", "single-kernel", "multilinear", "window-sweep", "totem", "medformer", "kairos",
                   "pathformer", "scaleformer", "perimidformer", "mtst"],
                   help="Method selected by --preset paper")
    p.add_argument("--kernels", help="Comma-separated odd convolutional kernel lengths")
    p.add_argument("--overlap_stride", type=int, help="Stride for overlap_linear")
    p.add_argument("--fixed_equal_gates", action="store_true")
    p.add_argument("--single_kernel_size", type=int, default=7)
    p.add_argument("--domains", help="Comma-separated subset of the dataset's original evaluation domains")
    p.add_argument("--cinc2017_test_ratio", type=float, default=0.10)
    p.add_argument("--cinc2017_val_fraction_of_remaining", type=float, default=0.10)
    p.add_argument("--require_val", action="store_true", help="Require a separate validation split")

    # ── training ──
    p.add_argument("--epochs", type=int, default=999)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--min_delta", type=float, default=0.0)
    p.add_argument("--monitor", type=str, default="loss", choices=["rmse", "loss"])
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--test_batch_size", type=int, default=512)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-6)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--deterministic_strict", action="store_true")
    p.add_argument("--cudnn_benchmark", action="store_true")
    p.add_argument("--allow_tf32", action="store_true")    

    # ── model architecture ──
    p.add_argument("--n_class", type=int, default=None)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--mlp_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)

    # ── PathFormer ──
    p.add_argument("--pathformer_layers", type=int, default=None)
    p.add_argument("--pathformer_d_ff", type=int, default=None)
    p.add_argument("--pathformer_expert_patches", type=str, default="8,6,4,2")
    p.add_argument("--pathformer_k", type=int, default=None)
    p.add_argument("--pathformer_revin", action="store_true")
    p.add_argument("--pathformer_batch_norm", action="store_true")
    p.add_argument("--pathformer_residual_connection", type=int, default=1)
    p.add_argument("--pathformer_aux_weight", type=float, default=1e-2)

    # ── MedFormer ──
    p.add_argument("--medformer_layers", type=int, default=None)
    p.add_argument("--medformer_d_ff", type=int, default=None)
    p.add_argument("--medformer_patch_len_list", type=str, default="2,4,8")
    p.add_argument("--medformer_augmentations", type=str, default="none")
    p.add_argument("--medformer_single_channel", action="store_true")
    p.add_argument("--medformer_no_inter_attn", action="store_true")
    p.add_argument("--medformer_output_attention", action="store_true")

    # ── TOTEM VQ-VAE ──
    p.add_argument("--totem_per_seed", action="store_true")
    p.add_argument("--totem_num_residual_layers", type=int, default=2)
    p.add_argument("--totem_ckpt_dir", type=str, default=None)
    p.add_argument("--totem_epochs", type=int, default=50)
    p.add_argument("--totem_hidden_dim", type=int, default=128)
    p.add_argument("--totem_latent_dim", type=int, default=64)
    p.add_argument("--totem_num_embeddings", type=int, default=512)

    # ── Chapman ECG ──
    p.add_argument("--chapman_meta_4class", type=str, default=None)
    p.add_argument("--chapman_npz_dir", type=str, default=None)

    # ── Kairos ──
    p.add_argument("--kairos_model_name", type=str, default="")
    p.add_argument("--kairos_local_path", type=str, default="")
    p.add_argument("--kairos_local_dir", type=str, default="models/kairos")
    p.add_argument("--kairos_freeze_backbone", action="store_true")
    p.add_argument("--kairos_token_pool", type=str, default="mean", choices=["mean", "max", "first"])
    p.add_argument("--kairos_channel_pool", type=str, default="mean", choices=["mean", "concat"])
    p.add_argument("--kairos_context_length", type=int, default=0)
    p.add_argument("--kairos_prediction_length", type=int, default=1)
    p.add_argument("--kairos_input_patch_size", type=int, default=16)
    p.add_argument("--kairos_input_patch_stride", type=int, default=16)
    p.add_argument("--kairos_levels", type=int, default=3)
    p.add_argument("--kairos_n_activated_experts", type=int, default=3)
    p.add_argument("--kairos_n_null_experts", type=int, default=0)
    p.add_argument("--kairos_moe_inter_dim", type=int, default=128)
    p.add_argument("--kairos_num_decoder_segments", type=int, default=1)
    p.add_argument("--kairos_num_layers", type=int, default=None)
    p.add_argument("--kairos_num_decoder_layers", type=int, default=1)
    p.add_argument("--kairos_d_model", type=int, default=None)
    p.add_argument("--kairos_d_ff", type=int, default=None)
    p.add_argument("--kairos_num_heads", type=int, default=None)
    p.add_argument("--kairos_d_kv", type=int, default=None)
    p.add_argument("--kairos_dense_act_fn", type=str, default="gelu_new")
    p.add_argument("--kairos_feed_forward_proj", type=str, default="relu")
    p.add_argument("--kairos_use_reg_token", action="store_true")

    # ── MTST ──
    p.add_argument("--mtst_patch_len_ls", "--mtst_patch_len",
                   dest="mtst_patch_len_ls", type=str, default="",
                   help="Comma-separated MTST patch lengths, e.g. 4,8,16")
    p.add_argument("--mtst_stride_ls", "--mtst_stride",
                   dest="mtst_stride_ls", type=str, default="",
                   help="Comma-separated MTST patch strides, e.g. 1,2,4")
    p.add_argument("--mtst_pool_mode", "--mtst_pool_mod",
                   dest="mtst_pool_mode", type=str, default="mean",
                   choices=["mean", "cls"])
    p.add_argument("--mtst_layers", type=int, default=None)
    p.add_argument("--mtst_d_ff", type=int, default=None)
    p.add_argument("--mtst_max_len", type=int, default=None)
    p.add_argument("--mtst_rel_pe", type=str, default="rel_sin")
    p.add_argument("--mtst_padding_patch", type=str, default="end",
                   choices=["end", "none"])
    p.add_argument("--mtst_revin", action="store_true")
    p.add_argument("--mtst_res_attn", action="store_true")

    p.add_argument("--scaleformer_scales", default="8,4,2,1")
    p.add_argument("--perimid_top_k", type=int, default=3)
    p.add_argument("--perimid_moving_avg", type=int, default=25)

    # ── sweep ──
    p.add_argument("--patch_sizes", type=str, default="1,2,4,8,16,32,64,128")
    p.add_argument("--seeds", type=str, default="1,11,21")
    p.add_argument("--notes", type=str, default="")

    # ── output ──
    p.add_argument("--out_root", type=str, default="runs_ieee")
    p.add_argument("--device", type=str, default="Phones",
                   choices=["Phones", "Watch"])

    cli_args = p.parse_args()
    if selected.config is not None:
        if selected.preset is not None:
            p.error("Choose either --config or --preset")
        settings = migrate_run_names(json.loads(selected.config.read_text()))
        allowed = set(vars(cli_args)) - {"config", "preset"}
        unknown = settings.keys() - allowed
        if unknown:
            p.error(f"Unrecognized config keys: {', '.join(sorted(unknown))}")
        p.set_defaults(**settings)
        cli_args = p.parse_args()
    if selected.preset == "paper":
        config_path = Path(__file__).resolve().parent / "configs" / "paper.json"
        config = json.loads(config_path.read_text())
        spec = config["datasets"][cli_args.dataset]
        if not spec.get("available", True):
            p.error(spec["reason"] + " See docs/DATASETS.md.")
        method = cli_args.method
        method_settings = dict(config["methods"][method])
        method_settings.update(config["groups"][spec["group"]].get(method, {}))
        method_settings.update(spec.get("overrides", {}).get(method, {}))
        p.set_defaults(**(config["training"] | spec.get("settings", {}) | method_settings))
        cli_args = p.parse_args()
    elif selected.config is None and cli_args.method != "multitaper":
        p.error("--method requires --preset paper; use --tokenizer or --backbone for direct runs")
    if cli_args.overlap_stride is not None and cli_args.overlap_stride < 1:
        p.error("--overlap_stride must be positive")
    if cli_args.kernels is not None:
        try:
            kernels = [int(length) for length in cli_args.kernels.split(",")]
        except ValueError:
            p.error("--kernels must be a comma-separated list of positive odd integers")
        if any(length < 1 or length % 2 == 0 for length in kernels):
            p.error("--kernels must be a comma-separated list of positive odd integers")
    return cli_args


def make_run_dir(root: str, tag: str):
    os.makedirs(root, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(root, f"{tag}_{ts}_{time.time_ns() % 1_000_000_000:09d}")
    os.makedirs(run_dir)
    return run_dir


def main():
    args = parse_args()
    args.n_class = resolve_n_class(args)
    rank, local_rank, world_size, device = ddp_setup()

    # Default checkpoint dirs
    if getattr(args, "totem_ckpt_dir", None) is None:
        args.totem_ckpt_dir = f"ckpts/totem_vqvae_{args.dataset}"

    # Create run dir on rank 0 and broadcast
    if is_main(rank):
        run_dir = make_run_dir(
            args.out_root,
            tag=f"{args.dataset}_patches_{args.tokenizer}_{args.backbone}")
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            saved_config = {key: value for key, value in vars(args).items() if key not in {"config", "preset"}}
            saved_config["tokenizer_naming_version"] = TOKENIZER_NAMING_VERSION
            json.dump(saved_config, f, indent=2)
    else:
        run_dir = None

    dist.barrier()
    obj = [run_dir]
    dist.broadcast_object_list(obj, src=0)
    run_dir = obj[0]

    domains = set_domains(args.dataset)
    if args.domains is not None:
        domain_map = {str(domain): domain for domain in domains}
        requested = [domain.strip() for domain in args.domains.split(",")]
        if any(domain not in domain_map for domain in requested) or len(set(requested)) != len(requested):
            raise ValueError(f"--domains must select distinct values from {domains}")
        domains = [domain_map[domain] for domain in requested]
    patch_sizes = [int(x) for x in args.patch_sizes.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    backbone_l = str(getattr(args, "backbone", "Transformer")).strip().lower()
    if backbone_l in ("pathformer", "medformer", "totem", "mtst"):
        patch_sizes = patch_sizes[:1] if patch_sizes else [1]

    if is_main(rank):
        print(f"world_size={world_size} device={device} run_dir={run_dir}")
        print("domains:", domains)
        print("seeds:", seeds)
        print("patch_sizes:", patch_sizes)
        print(f"epochs_max={args.epochs} patience={args.patience} "
              f"monitor={args.monitor} min_delta={args.min_delta}")
        print(f"n_class={args.n_class}")

    for seed in seeds:
        set_seed(seed + rank)
        for td in domains:
            for P in patch_sizes:
                dist.barrier()
                train_one_run_ddp(
                    args=args, seed=seed, target_domain=td, patch_size=P,
                    rank=rank, local_rank=local_rank,
                    world_size=world_size, device=device, run_dir=run_dir,
                )

    dist.barrier()

    if is_main(rank):
        from runner.printing import print_summary
        summary = summarize_csv(run_dir, args.dataset)
        if summary is not None:
            print_summary(summary, args.dataset)
            with open(os.path.join(run_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)

        print("\nSaved:", run_dir)

    ddp_cleanup()


if __name__ == "__main__":
    main()
