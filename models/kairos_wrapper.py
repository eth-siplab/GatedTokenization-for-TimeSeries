import math
import os
import sys
from contextlib import nullcontext

import torch
import torch.nn as nn


def _largest_power_of_two_leq(n: int) -> int:
    n = max(1, int(n))
    return 1 << (n.bit_length() - 1)


def _resolve_patch_size(seq_len: int, requested: int) -> int:
    base = max(1, min(int(seq_len), int(requested)))
    return _largest_power_of_two_leq(base)


def _resolve_levels(patch_size: int, requested: int) -> int:
    max_levels = int(math.log2(max(1, patch_size))) + 1
    return max(1, min(int(requested), max_levels))


def _prepare_kairos_import(args):
    kairos_root = os.path.abspath(getattr(args, "kairos_local_dir", "models/kairos"))
    if not os.path.isdir(kairos_root):
        raise RuntimeError(
            f"Kairos repo not found at {kairos_root!r}. See docs/REPRODUCTION.md for the pinned upstream checkout."
        )

    if kairos_root not in sys.path:
        sys.path.insert(0, kairos_root)

    try:
        from tsfm.model.kairos import KairosConfig, KairosModel  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Failed to import Kairos. The upstream checkout is present, but its runtime dependencies are missing or incompatible. "
            "Kairos expects at least `transformers==4.56.1` and `jaxtyping==0.3.1`. "
            f"Original import error: {type(e).__name__}: {e}"
        ) from e

    return KairosConfig, KairosModel


def _build_kairos_config(args, seq_len: int, KairosConfig):
    raw_d_model = getattr(args, "kairos_d_model", None)
    raw_num_heads = getattr(args, "kairos_num_heads", None)
    raw_d_ff = getattr(args, "kairos_d_ff", None)
    raw_num_layers = getattr(args, "kairos_num_layers", None)
    raw_num_decoder_layers = getattr(args, "kairos_num_decoder_layers", None)
    raw_d_kv = getattr(args, "kairos_d_kv", None)
    raw_context_length = getattr(args, "kairos_context_length", None)
    raw_prediction_length = getattr(args, "kairos_prediction_length", None)
    raw_patch_size = getattr(args, "kairos_input_patch_size", None)
    raw_patch_stride = getattr(args, "kairos_input_patch_stride", None)
    raw_levels = getattr(args, "kairos_levels", None)
    raw_n_activated = getattr(args, "kairos_n_activated_experts", None)
    raw_n_null = getattr(args, "kairos_n_null_experts", None)
    raw_moe_inter = getattr(args, "kairos_moe_inter_dim", None)
    raw_num_decoder_segments = getattr(args, "kairos_num_decoder_segments", None)

    d_model = int(raw_d_model if raw_d_model is not None else getattr(args, "dim", 64))
    num_heads = max(1, int(raw_num_heads if raw_num_heads is not None else getattr(args, "heads", 4)))
    d_ff = int(raw_d_ff if raw_d_ff is not None else getattr(args, "mlp_dim", 128))

    requested_patch = raw_patch_size if raw_patch_size is not None else min(16, seq_len)
    patch_size = _resolve_patch_size(seq_len, requested_patch)
    requested_stride = raw_patch_stride if raw_patch_stride is not None else patch_size
    patch_stride = max(1, min(int(requested_stride), patch_size))
    levels = _resolve_levels(patch_size, raw_levels if raw_levels is not None else 3)

    n_null_experts = max(0, int(raw_n_null if raw_n_null is not None else 0))
    n_experts = levels + n_null_experts
    target_dist = [1.0 / n_experts] * n_experts

    return KairosConfig(
        context_length=max(int(raw_context_length if raw_context_length not in (None, 0) else seq_len), int(seq_len)),
        prediction_length=max(1, int(raw_prediction_length if raw_prediction_length not in (None, 0) else 1)),
        input_patch_size=patch_size,
        input_patch_stride=patch_stride,
        levels=levels,
        n_activated_experts=max(1, min(int(raw_n_activated if raw_n_activated is not None else 1), levels)),
        n_null_experts=n_null_experts,
        moe_inter_dim=max(d_model, int(raw_moe_inter if raw_moe_inter is not None else d_ff)),
        num_decoder_segments=max(1, int(raw_num_decoder_segments if raw_num_decoder_segments not in (None, 0) else 1)),
        target_dist=target_dist,
        d_model=d_model,
        d_ff=d_ff,
        num_layers=max(1, int(raw_num_layers if raw_num_layers is not None else getattr(args, "depth", 8))),
        num_decoder_layers=max(1, int(raw_num_decoder_layers if raw_num_decoder_layers is not None else 1)),
        num_heads=num_heads,
        d_kv=max(1, int(raw_d_kv if raw_d_kv is not None else max(1, d_model // num_heads))),
        dropout_rate=float(getattr(args, "dropout", 0.1)),
        dense_act_fn=str(getattr(args, "kairos_dense_act_fn", "gelu_new")),
        feed_forward_proj=str(getattr(args, "kairos_feed_forward_proj", "relu")),
        use_reg_token=bool(getattr(args, "kairos_use_reg_token", False)),
    )


def _load_kairos_backbone(args, seq_len: int):
    KairosConfig, KairosModel = _prepare_kairos_import(args)

    local_path = str(getattr(args, "kairos_local_path", "")).strip()
    model_name = str(getattr(args, "kairos_model_name", "")).strip()
    target = local_path or model_name

    if target:
        try:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(target, trust_remote_code=True)
            print(f"[kairos] Loaded pretrained backbone from {target}")
            return model
        except Exception as e:
            raise RuntimeError(
                f"Failed to load pretrained Kairos weights from {target!r}. "
                "If you want architecture-only training, leave --kairos_model_name and --kairos_local_path empty. "
                f"Original error: {type(e).__name__}: {e}"
            ) from e

    config = _build_kairos_config(args, seq_len=seq_len, KairosConfig=KairosConfig)
    print(
        "[kairos] Initializing Kairos from config "
        f"(d_model={config.d_model}, layers={config.num_layers}, heads={config.num_heads}, "
        f"patch={config.input_patch_size}, levels={config.levels})"
    )
    return KairosModel(config)


def _pool_tokens(hidden_states: torch.Tensor, attention_mask: torch.Tensor, mode: str) -> torch.Tensor:
    mask = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
    if mode == "mean":
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    if mode == "max":
        masked = hidden_states.masked_fill(mask == 0, torch.finfo(hidden_states.dtype).min)
        return masked.max(dim=1).values
    if mode == "first":
        return hidden_states[:, 0, :]
    raise ValueError(f"Unsupported kairos token pooling mode: {mode}")


class KairosClassifier(nn.Module):
    def __init__(self, args, n_channels: int, seq_len: int, n_classes: int):
        super().__init__()
        self.n_channels = int(n_channels)
        self.seq_len = int(seq_len)
        self.n_classes = int(n_classes)
        self.freeze_backbone = bool(getattr(args, "kairos_freeze_backbone", False))
        self.token_pool = str(getattr(args, "kairos_token_pool", "mean")).lower()
        self.channel_pool = str(getattr(args, "kairos_channel_pool", "mean")).lower()

        self.kairos = _load_kairos_backbone(args, seq_len=seq_len)
        self.hidden_dim = int(getattr(self.kairos.config, "d_model", getattr(args, "dim", 64)))

        if self.freeze_backbone:
            for p in self.kairos.parameters():
                p.requires_grad = False

        feat_dim = self.hidden_dim if self.channel_pool == "mean" else (self.hidden_dim * self.n_channels)
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(getattr(args, "dropout", 0.1))),
            nn.Linear(self.hidden_dim, self.n_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.kairos.eval()
        return self

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3:
            raise ValueError(f"KairosClassifier expects input of shape (B, C, T), got {tuple(x.shape)}")

        if x.shape[1] != self.n_channels and x.shape[2] == self.n_channels:
            x = x.transpose(1, 2).contiguous()

        x = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        B, C, T = x.shape
        if T != self.seq_len:
            raise ValueError(f"KairosClassifier was built for T={self.seq_len}, got T={T}")

        # Kairos consumes 1D series. For multi-channel datasets we encode each channel independently
        # and then we can concat or mean pool the per-channel representations into a single embedding.
        x_flat = x.reshape(B * C, T)
        mask = torch.ones_like(x_flat, dtype=x_flat.dtype, device=x_flat.device)

        ctx = torch.no_grad() if self.freeze_backbone else nullcontext()
        with ctx:
            hidden_states, _, _, attention_mask, _, _ = self.kairos.encode(
                context=x_flat, mask=mask, output_attentions=False
            )

        feat = _pool_tokens(hidden_states, attention_mask, self.token_pool)
        feat = feat.reshape(B, C, self.hidden_dim)

        if self.channel_pool == "mean":
            feat = feat.mean(dim=1)
        elif self.channel_pool == "concat":
            feat = feat.reshape(B, C * self.hidden_dim)
        else:
            raise ValueError(f"Unsupported kairos channel pooling mode: {self.channel_pool}")

        feat = torch.nan_to_num(feat, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        logits = self.classifier(feat)
        logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        return logits, feat, 0.0
