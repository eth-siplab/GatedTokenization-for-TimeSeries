from torch import nn
from torch.nn import functional as F


class SingleKernelTokenizer(nn.Module):
    """
    Single-conv baseline with stride=patch_size -> one token per patch.
    Input:  (B, C, T)
    Output: (B, N, dim)
    """
    def __init__(self, n_channel, dim=128, patch_size=16, kernel_size=17, dilation=1):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.C = n_channel
        self.P = patch_size
        self.dim = dim
        pad = ((kernel_size - 1) * dilation) // 2
        self.conv = nn.Conv1d(
            n_channel, dim, kernel_size=kernel_size,
            dilation=dilation, stride=patch_size, padding=pad, bias=False
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, T = x.shape
        if C != self.C:
            raise ValueError(f"Expected {self.C} channels, got {C}")

        P = self.P
        pad_t = (P - (T % P)) % P
        if pad_t:
            x = F.pad(x, (0, pad_t), mode="reflect")

        out = self.conv(x).transpose(1, 2)  # (B, N, dim)
        out = self.norm(out)
        return out


SingleKernelPatchEmbedding = SingleKernelTokenizer
