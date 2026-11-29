"""Overlapping linear patch tokenization."""

from einops import rearrange
from torch import nn
from torch.nn import functional as F


def _token_count(length, patch_size, stride):
    return ((max(length - patch_size, 0) + stride - 1) // stride) + 1


def overlap_patches(x, patch_size, stride):
    length = x.shape[-1]
    n_tokens = _token_count(length, patch_size, stride)
    target_len = (n_tokens - 1) * stride + patch_size
    pad_t = max(0, target_len - length)
    if pad_t:
        x = F.pad(x, (0, pad_t), mode="constant", value=0.0)
    x = x.unfold(dimension=-1, size=patch_size, step=stride)
    return rearrange(x, "b c n p -> b n (p c)")


class OverlappingLinearTokenizer(nn.Linear):
    """Project strided patches from (B, C, T) to (B, N, dim)."""

    def __init__(self, n_channel, dim, patch_size, stride=None):
        super().__init__(n_channel * patch_size, dim)
        self.patch_size = patch_size
        self.stride = stride if stride is not None else max(1, patch_size // 2)

    def token_count(self, length):
        return _token_count(length, self.patch_size, self.stride)

    def forward(self, x):
        return super().forward(overlap_patches(x, self.patch_size, self.stride))
