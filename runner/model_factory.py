"""
Model construction: Transformer and baseline adapters.
Tokenizer auto-training for TOTEM VQ-VAE.
"""

import os
import sys
import importlib
from types import SimpleNamespace
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset

from models.backbones import Transformer

def _count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def _parse_int_list(s: str):
    return [int(x.strip()) for x in str(s).split(",") if str(x).strip()]


# ─────────────────────────────────────────────────────
# TOTEM tokenizer: auto-train or load
# ─────────────────────────────────────────────────────
def totem_checkpoint_path(args):
    domain = str(getattr(args, "target_domain", "0"))
    base = getattr(args, "totem_ckpt_dir", None) or f"ckpts/totem_vqvae_{args.dataset}"
    if getattr(args, "totem_per_seed", False):
        base = os.path.join(base, f"seed_{args.totem_seed}")
    return Path(base) / f"td_{domain}" / "best.pt"


def _get_totem_tokenizer(args, device, data_splits=None):
    from models.totem.vqvae_model import TOTEMVQVAE
    from models.totem.training import SignalDataset

    # Per target_domain checkpoint to avoid data leakage
    td = str(getattr(args, "target_domain", "0"))
    ckpt_path = totem_checkpoint_path(args)
    ckpt_dir = str(ckpt_path.parent)

    if os.path.exists(ckpt_path):
        print(f"[totem] Loading existing tokenizer from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = TOTEMVQVAE(
            in_channels=int(ckpt.get("in_channels", 1)),
            hidden_dim=int(ckpt.get("hidden_dim", 128)),
            latent_dim=int(ckpt.get("latent_dim", 64)),
            num_embeddings=int(ckpt.get("num_embeddings", 512)),
            commitment_cost=float(ckpt.get("commitment_cost", 0.25)),
            num_residual_layers=int(ckpt.get("num_residual_layers", 2)),
            residual_hidden_size=int(ckpt.get("residual_hidden_size", 64)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        model.to(device)
        return model

    print(f"[totem] No tokenizer found at {ckpt_path}, training one (excluding domain {td})...")
    from models.totem.training import train_totem_vqvae
    from .data_utils import prep_dataset
    from torch.utils.data import ConcatDataset, DataLoader as DL

    if data_splits is None:
        train_obj, val_obj, _ = prep_dataset(args)
    else:
        train_obj, val_obj = data_splits

    def _to_dataset(obj):
        if obj is None:
            return None
        if isinstance(obj, DL):
            return obj.dataset
        if isinstance(obj, (list, tuple)) and len(obj) > 0 and isinstance(obj[0], DL):
            if len(obj) == 1:
                return obj[0].dataset
            return ConcatDataset([ldr.dataset for ldr in obj])
        return obj

    train_ds_raw = _to_dataset(train_obj)
    val_ds_raw = _to_dataset(val_obj)

    def _extract_signals(ds):
        """Extract the input signal (first element of each sample) as (C, T) tensors."""
        signals = []
        for i in range(len(ds)):
            item = ds[i]
            s = item[0] if isinstance(item, (tuple, list)) else item
            if not isinstance(s, torch.Tensor):
                s = torch.tensor(s, dtype=torch.float32)
            s = s.float()
            if s.ndim == 1:
                s = s.unsqueeze(0)  # (T,) → (1, T)
            # s is now (C, T) — keep all channels
            signals.append(s)
        return signals

    train_signals = _extract_signals(train_ds_raw)
    val_signals = _extract_signals(val_ds_raw) if val_ds_raw is not None else []

    # No external normalization needed — RevIN handles it inside the model
    print(f"[totem] n_train={len(train_signals)} n_val={len(val_signals)} (RevIN handles normalization)")

    train_ds = SignalDataset(train_signals)
    val_ds = SignalDataset(val_signals) if val_signals else None

    totem_epochs = int(getattr(args, "totem_epochs", 50))
    totem_hidden = int(getattr(args, "totem_hidden_dim", 128))
    totem_latent = int(getattr(args, "totem_latent_dim", 64))
    totem_codebook = int(getattr(args, "totem_num_embeddings", 512))

    vqvae = train_totem_vqvae(
        train_dataset=train_ds, val_dataset=val_ds,
        dataset_name=f"{args.dataset}_td{td}",
        in_channels=1,
        hidden_dim=totem_hidden, latent_dim=totem_latent,
        num_embeddings=totem_codebook,
        num_residual_layers=getattr(args, "totem_num_residual_layers", 2), residual_hidden_size=64,
        epochs=totem_epochs, batch_size=64, lr=3e-4,
        save_dir=ckpt_dir, device=str(device), print_every=5,
    )

    # ── Quick codebook health check ──
    vqvae.eval()
    vqvae.to(device)
    with torch.no_grad():
        code_counts = torch.zeros(totem_codebook, dtype=torch.long, device=device)
        for i in range(min(len(train_ds), 500)):
            sig = train_ds[i].unsqueeze(0).to(device)
            indices = vqvae.tokenize(sig)
            for idx in indices.reshape(-1):
                code_counts[idx.long()] += 1
        used = int((code_counts > 0).sum())
        probs = code_counts.float() / code_counts.sum().clamp(min=1)
        probs_nz = probs[probs > 0]
        ppl = float(torch.exp(-torch.sum(probs_nz * torch.log(probs_nz))))
        print(f"[totem] Codebook health: {used}/{totem_codebook} codes used, "
              f"perplexity={ppl:.1f}")

    print(f"[totem] Tokenizer trained and saved to {ckpt_dir}")
    return vqvae


# ─────────────────────────────────────────────────────
# PathFormer / MedFormer wrapper classes
# ─────────────────────────────────────────────────────
class PathFormerClassifier(nn.Module):
    def __init__(self, pathformer_model, n_channels, seq_len, n_classes):
        super().__init__()
        self.pathformer = pathformer_model
        self.n_channels = int(n_channels)
        self.seq_len = int(seq_len)
        self.n_classes = int(n_classes)
        d_model = int(getattr(pathformer_model, "d_model"))
        self.d_model = d_model

        # Instead of flattening all (C * T * d_model) into one giant linear:
        # 1. Average-pool over time → (B, C, d_model)
        # 2. Flatten → (B, C * d_model)
        # 3. Small MLP → (B, n_classes)
        feat_dim = self.n_channels * d_model
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, d_model),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        import torch
        pf = self.pathformer
        balance_loss = 0.0
        # x: (B, C, T) → (B, T, C) for PathFormer
        if x.dim() == 3 and x.shape[1] == self.n_channels:
            x = x.transpose(1, 2).contiguous()
        if getattr(pf, "revin", False):
            x = pf.revin_layer(x, "norm")
        out = pf.start_fc(x.unsqueeze(-1))  # (B, T, C, d_model)
        for layer in pf.AMS_lists:
            out, aux_loss = layer(out)
            balance_loss = balance_loss + aux_loss

        out = torch.nan_to_num(out, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)

        # out: (B, T, C, d_model) → average pool over time
        # Permute to (B, C, T, d_model), then mean over T
        out = out.permute(0, 2, 1, 3)         # (B, C, T, d_model)
        feat = out.mean(dim=2)                  # (B, C, d_model)
        feat = feat.reshape(feat.shape[0], -1)  # (B, C * d_model)
        feat = torch.nan_to_num(feat, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)

        logits = self.classifier(feat)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        return logits, feat, balance_loss

class MedFormerClassifier(nn.Module):
    def __init__(self, medformer_model, n_channels, n_classes):
        super().__init__()
        self.medformer = medformer_model
        self.n_channels = int(n_channels)
        self.n_classes = int(n_classes)

    def forward(self, x):
        import torch
        if x.dim() == 3 and x.shape[1] == self.n_channels:
            x = x.transpose(1, 2).contiguous()
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        logits = self.medformer(x, None, None, None)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        return logits

class ScaleFormerClassifier(nn.Module):
    def __init__(self, scaleformer_model, n_channels, n_classes, pred_len):
        super().__init__()
        self.scaleformer = scaleformer_model
        self.n_channels = int(n_channels)
        self.n_classes = int(n_classes)
        self.pred_len = int(pred_len)
        feat_dim = self.n_channels * self.pred_len
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, self.n_classes),
        )

    def forward(self, x):
        import torch
        # x: (B, C, T) -> (B, T, C) for ScaleFormer
        if x.dim() == 3 and x.shape[1] == self.n_channels:
            x_enc = x.transpose(1, 2).contiguous()
        else:
            x_enc = x

        B, T, C = x_enc.shape
        label_len = min(max(1, T // 2), T)
        pred_len = self.pred_len

        x_dec = torch.zeros(B, label_len + pred_len, C, device=x_enc.device, dtype=x_enc.dtype)
        x_dec[:, :label_len, :] = x_enc[:, -label_len:, :]

        # ScaleFormer expects time-feature marks; zeros are valid placeholders.
        x_mark_enc = torch.zeros(B, T, 4, device=x_enc.device, dtype=x_enc.dtype)
        x_mark_dec = torch.zeros(B, label_len + pred_len, 4, device=x_enc.device, dtype=x_enc.dtype)

        out = self.scaleformer(
            x_enc, x_mark_enc, x_dec, x_mark_dec,
            enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None
        )

        if isinstance(out, (list, tuple)):
            finest = out[-1]  # keep closest to original: use finest scale output
        else:
            finest = out
        if finest.dim() != 3:
            finest = finest.view(B, -1, C)
        finest_flat = finest.reshape(B, -1)
        target_fine = self.n_channels * self.pred_len
        if finest_flat.shape[1] > target_fine:
            finest_flat = finest_flat[:, :target_fine]
        elif finest_flat.shape[1] < target_fine:
            pad = torch.zeros(B, target_fine - finest_flat.shape[1], device=finest_flat.device, dtype=finest_flat.dtype)
            finest_flat = torch.cat([finest_flat, pad], dim=1)
        feat = finest_flat

        feat = torch.nan_to_num(feat, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        logits = self.classifier(feat)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        return logits, feat, 0.0

class PerimidFormerClassifier(nn.Module):
    def __init__(self, perimidformer_model, n_channels):
        super().__init__()
        self.perimidformer = perimidformer_model
        self.n_channels = int(n_channels)

    def forward(self, x):
        import torch
        # x: (B, C, T) -> (B, T, C), matching original classification path
        if x.dim() == 3 and x.shape[1] == self.n_channels:
            x = x.transpose(1, 2).contiguous()
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        logits = self.perimidformer(x, None, None, None)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        return logits

# ─────────────────────────────────────────────────────
# build_model dispatcher
# ─────────────────────────────────────────────────────
def build_model(args, C: int, T: int, patch_size: int,
                device: torch.device, local_rank: int, totem_splits=None):
    backbone_name = str(getattr(args, "backbone", "Transformer")).strip().lower()
    external_files = {
        "pathformer": "pathformer/PathFormer.py",
        "scaleformer": "scaleformer/InformerMS.py",
        "perimidformer": "perimidformer/PerimidFormer.py",
        "mtst": "mtst.py",
    }
    external_file = external_files.get(backbone_name)
    if external_file is not None and not (Path(__file__).resolve().parents[1] / "models" / external_file).is_file():
        raise RuntimeError(
            f"{args.backbone} requires the original adapted module models/{external_file}. "
            "See docs/REPRODUCTION.md for setup and availability."
        )

    if backbone_name == "totem":
        vqvae = _get_totem_tokenizer(args, device, totem_splits)
        return Transformer(
            n_channels=C, len_sw=T, n_classes=args.n_class,
            dim=args.dim, depth=args.depth, heads=args.heads,
            mlp_dim=args.mlp_dim, dropout=args.dropout,
            backbone=False, patch_size=patch_size,
            tokenizer="totem", vqvae=vqvae,
        ).to(device)

    if backbone_name == "transformer":
        return Transformer(
            n_channels=C, len_sw=T, n_classes=args.n_class,
            dim=args.dim, depth=args.depth, heads=args.heads,
            mlp_dim=args.mlp_dim, dropout=args.dropout,
            backbone=False, patch_size=patch_size,
            tokenizer=args.tokenizer,
            kernels=_parse_int_list(args.kernels) if getattr(args, "kernels", None) else None,
            overlap_stride=getattr(args, "overlap_stride", None),
            fixed_equal_gates=getattr(args, "fixed_equal_gates", False),
            single_kernel_size=getattr(args, "single_kernel_size", 7),
        ).to(device)
    
    if backbone_name == "kairos":
        from models.kairos_wrapper import KairosClassifier
        return KairosClassifier(
            args=args, n_channels=C, seq_len=T, n_classes=args.n_class,
        ).to(device)
    
    if backbone_name == "mtst":
        from models.mtst import MTSTClassifier

        patch_len_arg = getattr(args, "mtst_patch_len_ls", "")
        if patch_len_arg:
            patch_len_ls = _parse_int_list(patch_len_arg)
        else:
            patch_len_ls = [
                int(getattr(args, "mtst_high_res", 8)),
                int(getattr(args, "mtst_mid_res", 16)),
                int(getattr(args, "mtst_low_res", 48)),
            ]
        patch_len_ls = [p for p in patch_len_ls if p > 0]

        stride_arg = getattr(args, "mtst_stride_ls", "")
        if stride_arg:
            stride_ls = _parse_int_list(stride_arg)
        else:
            stride_ls = [max(1, p // 2) for p in patch_len_ls]
        if len(patch_len_ls) != len(stride_ls):
            raise ValueError(
                f"MTST patch_len_ls and stride_ls must have the same length, "
                f"got {patch_len_ls} and {stride_ls}"
            )
        bad_patch = [p for p in patch_len_ls if p > T]
        if bad_patch:
            raise ValueError(f"MTST patch lengths must be <= T={T}. Invalid: {bad_patch}")

        max_len = int(getattr(args, "mtst_max_len", None) or max(5000, T))
        n_layers = int(getattr(args, "mtst_layers", None) or args.depth)
        if int(args.dim) % int(args.heads) != 0:
            raise ValueError(
                f"MTST requires --dim divisible by --heads, got dim={args.dim}, heads={args.heads}"
            )
        return MTSTClassifier(
            input_dim=C,
            n_classes=args.n_class,
            seq_len=T,
            embed_dim=int(args.dim),
            heads=int(args.heads),
            dropout=float(args.dropout),
            n_layers=n_layers,
            d_ff=int(getattr(args, "mtst_d_ff", None) or args.mlp_dim),
            max_len=max_len,
            patch_len_ls=patch_len_ls,
            stride_ls=stride_ls,
            pool_mode=getattr(args, "mtst_pool_mode", "mean"),
            rel_pe=getattr(args, "mtst_rel_pe", "rel_sin"),
            padding_patch=getattr(args, "mtst_padding_patch", "end"),
            revin=bool(getattr(args, "mtst_revin", False)),
            res_attention=bool(getattr(args, "mtst_res_attn", False)),
        ).to(device)

    if backbone_name == "pathformer":
        pathformer_dir = os.path.join(os.path.dirname(__file__), "..",
                                      "models", "pathformer")
        if pathformer_dir not in sys.path:
            sys.path.insert(0, pathformer_dir)
        try:
            pathformer_mod = importlib.import_module("models.pathformer.PathFormer")
        except Exception as e:
            raise RuntimeError("Failed to import PathFormer.") from e

        layer_nums = int(getattr(args, "pathformer_layers", None) or args.depth)
        d_ff = int(getattr(args, "pathformer_d_ff", None) or args.mlp_dim)
        expert_patches = _parse_int_list(
            getattr(args, "pathformer_expert_patches", "8,6,4,2"))
        if not expert_patches:
            raise ValueError("--pathformer_expert_patches must have >= 1 patch size")
        bad = [p for p in expert_patches if (T % int(p)) != 0]
        if bad:
            raise ValueError(
                f"PathFormer expert patch sizes must divide T={T}. Invalid: {bad}")
        num_experts = len(expert_patches)
        k = int(getattr(args, "pathformer_k", None) or num_experts)
        k = max(1, min(k, num_experts))

        cfg = SimpleNamespace(
            layer_nums=layer_nums, num_nodes=C, pred_len=1, seq_len=T,
            k=k,
            num_experts_list=[num_experts] * layer_nums,
            patch_size_list=[list(expert_patches) for _ in range(layer_nums)],
            d_model=int(args.dim), d_ff=d_ff,
            residual_connection=int(getattr(args, "pathformer_residual_connection", 1)),
            revin=bool(getattr(args, "pathformer_revin", False)),
            gpu=int(local_rank),
            batch_norm=bool(getattr(args, "pathformer_batch_norm", False)),
        )
        pathformer_base = pathformer_mod.Model(cfg)
        return PathFormerClassifier(
            pathformer_model=pathformer_base,
            n_channels=C, seq_len=T, n_classes=args.n_class,
        ).to(device)

    if backbone_name == "medformer":
        try:
            medformer_mod = importlib.import_module("models.medformer.Medformer")
        except Exception as e:
            raise RuntimeError("Failed to import Medformer.") from e

        medformer_patches = _parse_int_list(
            str(getattr(args, "medformer_patch_len_list", "2,4,8")))
        bad = [p for p in medformer_patches if p > T]
        if bad:
            raise ValueError(
                f"MedFormer patch lengths must be <= T={T}. Invalid: {bad}")

        cfg = SimpleNamespace(
            task_name="classification", pred_len=1,
            output_attention=bool(getattr(args, "medformer_output_attention", False)),
            enc_in=C,
            single_channel=bool(getattr(args, "medformer_single_channel", False)),
            seq_len=T,
            patch_len_list=",".join(str(p) for p in medformer_patches),
            augmentations=str(getattr(args, "medformer_augmentations", "none")),
            d_model=int(args.dim), n_heads=int(args.heads),
            e_layers=int(getattr(args, "medformer_layers", None) or args.depth),
            d_ff=int(getattr(args, "medformer_d_ff", None) or args.mlp_dim),
            dropout=float(args.dropout), activation="gelu",
            no_inter_attn=bool(getattr(args, "medformer_no_inter_attn", False)),
            num_class=int(args.n_class),
        )
        medformer_base = medformer_mod.Model(cfg)
        return MedFormerClassifier(
            medformer_model=medformer_base,
            n_channels=C, n_classes=args.n_class,
        ).to(device)

    if backbone_name in ("perimidformer", "peri-midformer", "perimid"):
        try:
            perimid_mod = importlib.import_module("models.perimidformer.PerimidFormer")
        except Exception as e:
            raise RuntimeError("Failed to import Peri-midFormer.") from e

        top_k = int(getattr(args, "perimid_top_k", 3))
        layers = int(getattr(args, "perimid_layers", 2))
        d_model = int(getattr(args, "perimid_d_model", None) or args.dim)
        moving_avg = int(getattr(args, "perimid_moving_avg", 25))
        chan_in = int(getattr(args, "perimid_chan_in", C))
        feature_flows_dim = int(getattr(args, "perimid_feature_flows_dim", d_model * top_k * chan_in * 3))

        cfg = SimpleNamespace(
            task_name="classification",
            seq_len=T,
            label_len=max(1, T // 2),
            pred_len=1,
            top_k=top_k,
            chan_in=chan_in,
            d_model=d_model,
            feature_flows_dim=feature_flows_dim,
            n_heads=int(args.heads),
            layers=layers,
            moving_avg=moving_avg,
            factor=3,
            dropout=float(args.dropout),
            embed="timeF",
            freq="h",
            activation="gelu",
            output_attention=False,
            num_class=int(args.n_class),
        )
        perimid_base = perimid_mod.Model(cfg)
        return PerimidFormerClassifier(
            perimidformer_model=perimid_base,
            n_channels=C,
        ).to(device)

    if backbone_name in ("scaleformer", "scalefromer"):
        try:
            scaleformer_mod = importlib.import_module("models.scaleformer.InformerMS")
        except Exception as e:
            raise RuntimeError("Failed to import ScaleFormer.") from e

        scales = _parse_int_list(str(getattr(args, "scaleformer_scales", "8,4,2,1")))
        if not scales:
            scales = [1]
        if 1 not in scales:
            scales.append(1)
        scales = sorted({int(s) for s in scales if int(s) > 0}, reverse=True)

        pred_len = int(getattr(args, "scaleformer_pred_len", max(16, max(scales))))
        pred_len = max(pred_len, max(scales))
        d_layers = int(getattr(args, "scaleformer_d_layers", 1))
        factor = int(getattr(args, "scaleformer_factor", 3))
        scale_factor = int(getattr(args, "scaleformer_scale_factor", 2))
        if scale_factor < 1:
            raise ValueError(f"scaleformer_scale_factor must be >= 1, got {scale_factor}")

        cfg = SimpleNamespace(
            pred_len=pred_len,
            output_attention=False,
            prob_forecasting=False,
            c_out=C,
            enc_in=C,
            dec_in=C,
            d_model=int(args.dim),
            n_heads=int(args.heads),
            e_layers=int(getattr(args, "scaleformer_e_layers", None) or args.depth),
            d_layers=d_layers,
            d_ff=int(getattr(args, "scaleformer_d_ff", None) or args.mlp_dim),
            factor=factor,
            dropout=float(args.dropout),
            activation="gelu",
            distil=bool(getattr(args, "scaleformer_distil", False)),
            embed=str(getattr(args, "scaleformer_embed", "timeF")),
            freq=str(getattr(args, "scaleformer_freq", "h")),
            scale_factor=scale_factor,
            scales=scales,
        )
        scaleformer_base = scaleformer_mod.Model(cfg)
        return ScaleFormerClassifier(
            scaleformer_model=scaleformer_base,
            n_channels=C, n_classes=args.n_class, pred_len=pred_len,
        ).to(device)

    raise ValueError(f"Unsupported --backbone {args.backbone!r}")
