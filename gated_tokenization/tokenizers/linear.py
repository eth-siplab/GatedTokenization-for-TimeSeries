"""Non-overlapping linear patch tokenization."""

from einops import rearrange
from torch import nn
from torch.nn import functional as F


def linear_patches(x, patch_size):
    pad_t = (patch_size - x.shape[-1] % patch_size) % patch_size
    if pad_t:
        x = F.pad(x, (0, pad_t), mode="constant", value=0.0)
    return rearrange(x, "b c (n p) -> b n (p c)", p=patch_size)


class LinearTokenizer(nn.Linear):
    """Project non-overlapping patches from (B, C, T) to (B, N, dim)."""

    def __init__(self, n_channel, dim, patch_size):
        super().__init__(n_channel * patch_size, dim)
        self.patch_size = patch_size

    def forward(self, x):
        return super().forward(linear_patches(x, self.patch_size))
