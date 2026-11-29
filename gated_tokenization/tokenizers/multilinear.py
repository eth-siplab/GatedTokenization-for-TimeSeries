import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange


class MultilinearTokenizer(nn.Module):
    """
    Multi-linear views with stride=patch_size -> one token per patch.
    Input:  (B, C, T)
    Output: (B, N, dim)
    """
    def __init__(self, n_channel, dim=128, patch_size=16, patch_multipliers=(1, 3, 5)):
        super().__init__()
        self.C = n_channel
        self.P = patch_size
        self.dim = dim
        self.patch_multipliers = tuple(int(m) for m in patch_multipliers)
        if len(self.patch_multipliers) == 0:
            raise ValueError("patch_multipliers must be non-empty")
        if any(m <= 0 or (m % 2 == 0) for m in self.patch_multipliers):
            raise ValueError(f"All patch multipliers must be positive odd integers, got {self.patch_multipliers}")

        self.branch_patch_lens = [self.P * m for m in self.patch_multipliers]
        self.views = nn.ModuleList([
            nn.Linear(n_channel * L, dim) for L in self.branch_patch_lens
        ])
        self.view_gates = nn.Parameter(torch.zeros(len(self.views)))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, T = x.shape
        if C != self.C:
            raise ValueError(f"Expected {self.C} channels, got {C}")

        P = self.P
        pad_t = (P - (T % P)) % P
        if pad_t:
            x = F.pad(x, (0, pad_t), mode="constant", value=0.0)

        outs = []
        for L, view in zip(self.branch_patch_lens, self.views):
            ctx = (L - P) // 2
            if ctx > 0:
                x_ctx = F.pad(x, (ctx, ctx), mode="reflect")
            else:
                x_ctx = x
            # Keep token count aligned to base stride P while varying context length L.
            patches = x_ctx.unfold(dimension=-1, size=L, step=P)  # (B, C, N, L)
            patches = rearrange(patches, "b c n l -> b n (c l)")
            outs.append(view(patches))
        w = torch.sigmoid(self.view_gates)  # (K,)
        merged = sum(w[i] * outs[i] for i in range(len(outs)))  # (B, N, dim)
        return self.norm(merged)


MultiLinearPatchEmbedding = MultilinearTokenizer
