import math
import random
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F


class Jitter(nn.Module):
    def __init__(self, scale=0.1):
        super().__init__()
        self.scale = float(scale)

    def forward(self, x):
        if self.training:
            x = x + (torch.randn_like(x) * self.scale)
        return x


class Scale(nn.Module):
    def __init__(self, scale=0.1):
        super().__init__()
        self.scale = float(scale)

    def forward(self, x):
        if self.training:
            b, c, _ = x.shape
            x = x * (1 + torch.randn(b, c, 1, device=x.device, dtype=x.dtype) * self.scale)
        return x


class Flip(nn.Module):
    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = float(prob)

    def forward(self, x):
        if self.training and torch.rand(1, device=x.device) < self.prob:
            return torch.flip(x, dims=[-1])
        return x


class TemporalMask(nn.Module):
    def __init__(self, ratio=0.1):
        super().__init__()
        self.ratio = float(ratio)

    def forward(self, x):
        if self.training:
            _, _, t = x.shape
            n = max(0, min(t, int(t * self.ratio)))
            if n > 0:
                idx = torch.randperm(t, device=x.device)[:n]
                x = x.clone()
                x[:, :, idx] = 0
        return x


class ChannelMask(nn.Module):
    def __init__(self, ratio=0.1):
        super().__init__()
        self.ratio = float(ratio)

    def forward(self, x):
        if self.training:
            _, c, _ = x.shape
            n = max(0, min(c, int(c * self.ratio)))
            if n > 0:
                idx = torch.randperm(c, device=x.device)[:n]
                x = x.clone()
                x[:, idx, :] = 0
        return x


class FrequencyMask(nn.Module):
    def __init__(self, ratio=0.1):
        super().__init__()
        self.ratio = float(ratio)

    def forward(self, x):
        if self.training:
            t = x.shape[-1]
            x_fft = torch.fft.rfft(x, dim=-1)
            mask = (torch.rand(x_fft.shape, device=x.device) > self.ratio).to(x_fft.dtype)
            x_fft = x_fft * mask
            x = torch.fft.irfft(x_fft, n=t, dim=-1)
        return x


def get_augmentation(name: str) -> nn.Module:
    name = str(name).strip().lower()
    if name.startswith("jitter"):
        return Jitter(0.1 if len(name) == 6 else float(name[6:]))
    if name.startswith("scale"):
        return Scale(0.1 if len(name) == 5 else float(name[5:]))
    if name.startswith("drop"):
        return nn.Dropout(0.1 if len(name) == 4 else float(name[4:]))
    if name.startswith("flip"):
        return Flip(0.5 if len(name) == 4 else float(name[4:]))
    if name.startswith("frequency"):
        return FrequencyMask(0.1 if len(name) == 9 else float(name[9:]))
    if name.startswith("mask"):
        return TemporalMask(0.1 if len(name) == 4 else float(name[4:]))
    if name.startswith("channel"):
        return ChannelMask(0.1 if len(name) == 7 else float(name[7:]))
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unknown augmentation {name!r}")


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class CrossChannelTokenEmbedding(nn.Module):
    def __init__(self, c_in: int, l_patch: int, d_model: int, stride=None):
        super().__init__()
        if stride is None:
            stride = l_patch
        self.token_conv = nn.Conv2d(
            in_channels=1,
            out_channels=d_model,
            kernel_size=(c_in, l_patch),
            stride=(1, stride),
            padding=0,
            padding_mode="circular",
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.token_conv(x)


class ListPatchEmbedding(nn.Module):
    def __init__(
        self,
        enc_in: int,
        d_model: int,
        seq_len: int,
        patch_len_list,
        stride_list,
        dropout: float,
        augmentation=None,
        single_channel: bool = False,
    ):
        super().__init__()
        if augmentation is None:
            augmentation = ["none"]
        self.patch_len_list = list(patch_len_list)
        self.stride_list = list(stride_list)
        self.paddings = nn.ModuleList([nn.ReplicationPad1d((0, int(s))) for s in stride_list])
        self.single_channel = bool(single_channel)

        self.value_embeddings = nn.ModuleList(
            [
                CrossChannelTokenEmbedding(
                    c_in=int(enc_in) if not self.single_channel else 1,
                    l_patch=int(p),
                    d_model=int(d_model),
                )
                for p in patch_len_list
            ]
        )
        self.position_embedding = PositionalEmbedding(d_model=int(d_model))
        self.channel_embedding = PositionalEmbedding(d_model=int(seq_len))
        self.dropout = nn.Dropout(float(dropout))
        self.augmentations = nn.ModuleList([get_augmentation(a) for a in augmentation])
        self.learnable_embeddings = nn.ParameterList(
            [nn.Parameter(torch.randn(1, int(d_model))) for _ in patch_len_list]
        )

    def forward(self, x):
        # x: [B, T, C]
        x = x.permute(0, 2, 1)  # [B, C, T]
        if self.single_channel:
            b, c, l = x.shape
            x = x.reshape(b * c, 1, l)

        x_list = []
        for padding, value_embedding in zip(self.paddings, self.value_embeddings):
            x_copy = x.clone()
            aug_idx = random.randint(0, len(self.augmentations) - 1)
            x_new = self.augmentations[aug_idx](x_copy)
            x_new = x_new + self.channel_embedding(x_new)
            x_new = padding(x_new).unsqueeze(1)       # [B,1,C,T+stride]
            x_new = value_embedding(x_new)            # [B,D,1,P]
            x_new = x_new.squeeze(2).transpose(1, 2)  # [B,P,D]
            x_list.append(x_new)

        out = [
            self.dropout(x_i + cxt + self.position_embedding(x_i))
            for x_i, cxt in zip(x_list, self.learnable_embeddings)
        ]
        return out


class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super().__init__()
        self.scale = scale
        self.mask_flag = bool(mask_flag)
        self.output_attention = bool(output_attention)
        self.dropout = nn.Dropout(float(attention_dropout))

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        _, _, h, e = queries.shape
        scale = self.scale or (1.0 / sqrt(e))
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        if self.mask_flag and attn_mask is not None and hasattr(attn_mask, "mask"):
            scores = scores.masked_fill(attn_mask.mask, float("-inf"))

        attn = self.dropout(torch.softmax(scale * scores, dim=-1))
        out = torch.einsum("bhls,bshd->blhd", attn, values)
        return (out.contiguous(), attn if self.output_attention else None)


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = int(n_heads)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        b, l, _ = queries.shape
        _, s, _ = keys.shape
        h = self.n_heads
        q = self.query_projection(queries).view(b, l, h, -1)
        k = self.key_projection(keys).view(b, s, h, -1)
        v = self.value_projection(values).view(b, s, h, -1)
        out, attn = self.inner_attention(q, k, v, attn_mask, tau=tau, delta=delta)
        out = out.view(b, l, -1)
        return self.out_projection(out), attn


class MedformerLayer(nn.Module):
    def __init__(self, num_blocks, d_model, n_heads, dropout=0.1, output_attention=False, no_inter=False):
        super().__init__()
        self.intra_attentions = nn.ModuleList(
            [
                AttentionLayer(
                    FullAttention(False, factor=1, attention_dropout=dropout, output_attention=output_attention),
                    d_model,
                    n_heads,
                )
                for _ in range(int(num_blocks))
            ]
        )
        if no_inter or int(num_blocks) <= 1:
            self.inter_attention = None
        else:
            self.inter_attention = AttentionLayer(
                FullAttention(False, factor=1, attention_dropout=dropout, output_attention=output_attention),
                d_model,
                n_heads,
            )

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        attn_mask = attn_mask or ([None] * len(x))
        x_intra, attn_out = [], []
        for x_in, layer, mask in zip(x, self.intra_attentions, attn_mask):
            x_out, attn = layer(x_in, x_in, x_in, attn_mask=mask, tau=tau, delta=delta)
            x_intra.append(x_out)
            attn_out.append(attn)

        if self.inter_attention is not None:
            routers = torch.cat([xi[:, -1:] for xi in x_intra], dim=1)
            x_inter, attn_inter = self.inter_attention(routers, routers, routers, attn_mask=None, tau=tau, delta=delta)
            x_final = [torch.cat([xi[:, :-1], x_inter[:, i : i + 1]], dim=1) for i, xi in enumerate(x_intra)]
            attn_out.append(attn_inter)
            return x_final, attn_out
        return x_intra, attn_out


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff, dropout, activation="relu"):
        super().__init__()
        d_ff = d_ff or (4 * d_model)
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(float(dropout))
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        new_x, attn = self.attention(x, attn_mask=attn_mask, tau=tau, delta=delta)
        x = [_x + self.dropout(_nx) for _x, _nx in zip(x, new_x)]
        y = x = [self.norm1(_x) for _x in x]
        y = [self.dropout(self.activation(self.conv1(_y.transpose(-1, 1)))) for _y in y]
        y = [self.dropout(self.conv2(_y).transpose(-1, 1)) for _y in y]
        return [self.norm2(_x + _y) for _x, _y in zip(x, y)], attn


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None, tau=None, delta=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
            attns.append(attn)

        x = torch.cat([xi[:, -1, :].unsqueeze(1) for xi in x], dim=1)
        if self.norm is not None:
            x = self.norm(x)
        return x, attns

