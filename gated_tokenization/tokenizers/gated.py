"""Gated summation of convolutional views on a shared token grid."""

import torch
from torch import nn
from torch.nn import functional as F


class GatedTokenizer(nn.Module):
    """Map (B, C, T) signals to (B, ceil(T / patch_size), dim) tokens.

    Each branch has its own bias-free convolution. The scalar sigmoid
    weights multiply the branch outputs before summation and layer normalization.
    Set fixed_equal_gates for weights of 0.5, or repeat a kernel length in
    kernels for the same-kernel ablation with independent branch parameters.
    """
    def __init__(self, n_channel, dim=128, patch_size=16, kernels=(9, 17, 33), dilations=None, *, fixed_equal_gates=False):
        super().__init__()
        self.C = n_channel
        self.dim = dim
        self.P = patch_size
        self.kernels = tuple(int(k) for k in kernels)
        self.use_fixed_equal_gates = fixed_equal_gates
        self.fixed_gate_value = 0.5

        if dilations is None:
            dilations = [1] * len(kernels)
        assert len(kernels) == len(dilations)
        self.dilations = tuple(int(d) for d in dilations)

        self.views = nn.ModuleList()

        for k, d in zip(kernels, dilations):
            assert k % 2 != 0, f"Kernel size {k} must be odd for symmetric padding!"
            # padding to preserve alignment; stride collapses to patches
            pad = ((k - 1) * d) // 2

            self.views.append(
                nn.Conv1d(n_channel, dim, kernel_size=k, dilation=d, stride=patch_size, padding=pad, bias=False)
            )
        self.view_gates = nn.Parameter(torch.zeros(len(kernels)))

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        x: (B, C, T) -> (B, N, dim)
        """
        B, C, T = x.shape
        if C != self.C:
            raise ValueError(f"Expected {self.C} channels, got {C}")

        # Pad sequence to be cleanly divisible by patch_size
        P = self.P
        pad_t = (P - (T % P)) % P
        if pad_t:
            x = F.pad(x, (0, pad_t), mode="reflect")

        # Apply each convolutional view
        outs = [view(x) for view in self.views]
        learned_w = torch.sigmoid(self.view_gates)
        if self.use_fixed_equal_gates:
            # Keep view_gates in the autograd/DDP graph while forcing a fixed ablation weight.
            w = learned_w * 0.0 + self.fixed_gate_value
        else:
            w = learned_w       # (K,)

        merged = sum(w[i] * outs[i] for i in range(len(outs)))

        merged = merged.transpose(1, 2)

        # Apply LayerNorm over the final 'dim'
        out = self.norm(merged)

        return out

    @torch.no_grad()
    def gate_summary(self):
        raw = self.view_gates.detach().cpu()
        sigmoid = torch.sigmoid(raw)
        denom = sigmoid.sum().clamp_min(1e-12)
        normalized = sigmoid / denom
        return {
            "kernels": list(self.kernels),
            "dilations": list(self.dilations),
            "raw_gates": raw.tolist(),
            "sigmoid_gates": sigmoid.tolist(),
            "normalized_gates": normalized.tolist(),
        }

# Historical import and serialized class name.
MultiKernelPatchEmbedding = GatedTokenizer
