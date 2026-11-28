"""
TOTEM VQ-VAE: Time-domain tokenizer for time series.

Based on: Talukder et al., "TOTEM: TOkenized Time Series EMbeddings for
General Time Series Analysis" (TMLR 2024).

Key design choices from the paper:
  - RevIN (Reversible Instance Normalization) built into the model
  - Encoder: stack of strided 1D convolutions (dilation=1, non-causal)
  - Decoder: mirror of encoder with transposed convolutions
  - Residual blocks: 2 non-causal, non-dilated 1D conv layers each
  - VQ bottleneck: standard VQ with stop-gradient (eq. 1 in paper)
  - Compression factor F=4
  - Multivariate data flattened along sensor channel → univariate

From the paper:
  "TOTEM uses a stack of strided 1D convolutions with a dilation of 1
   such that it can account for every time step."

  "the use of RevIN allows TOTEM to remain effective by only learning a
   small set of normalized waveforms, and if the unnormalized reconstruction
   is required for a downstream task, the normalization parameters can also
   be passed to the decoder"

Hyperparameters (from paper Appendix):
  - num_residual_layers = 2
  - residual_hidden_size = 64
  - block_hidden_size = 128
  - compression factor F = 4
  - commitment loss weight beta = 0.25
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────
# RevIN (Reversible Instance Normalization)
# ─────────────────────────────────────────────────────
class RevIN(nn.Module):
    """
    Reversible Instance Normalization from Kim et al., ICLR 2022.
    Normalizes input per-instance, stores stats for denormalization.
    Used in TOTEM to "only learn a small set of normalized waveforms".
    """

    def __init__(self, num_features: int = 1, eps: float = 1e-5,
                 affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(1, num_features, 1))
            self.affine_bias = nn.Parameter(torch.zeros(1, num_features, 1))

        # These will be set during normalize() and used in denormalize()
        self.mean = None
        self.std = None

    def normalize(self, x):
        """
        x: (B, C, T) → normalized x, stores mean/std for denorm.
        """
        self.mean = x.mean(dim=-1, keepdim=True).detach()
        self.std = (x.std(dim=-1, keepdim=True) + self.eps).detach()
        x = (x - self.mean) / self.std
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def denormalize(self, x):
        """
        x: (B, C, T) → denormalized using stored mean/std.
        """
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps)
        x = x * self.std + self.mean
        return x


# ─────────────────────────────────────────────────────
# Vector Quantizer (standard, matching paper eq. 1)
# ─────────────────────────────────────────────────────
class VectorQuantizer(nn.Module):
    """
    Standard Vector Quantization with stop-gradient, matching TOTEM paper eq. 1:
        L_vq  = ||sg[z] - z_hat||^2
        L_cmt = beta * ||z - sg[z_hat]||^2

    The codebook is updated via straight-through gradient + the VQ loss.

    Input:  (B, D, T')  continuous latent
    Output: (B, D, T')  quantized latent, vq_loss, commitment_loss, indices
    """

    def __init__(self, num_embeddings: int, embedding_dim: int,
                 commitment_cost: float = 0.25):
        super().__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(self.K, self.D)
        # Uniform initialization as in original VQ-VAE
        self.embedding.weight.data.uniform_(-1.0 / self.K, 1.0 / self.K)

    def forward(self, z):
        """
        z: (B, D, T')
        Returns: z_q (B, D, T'), loss, indices (B, T'), perplexity
        """
        B, D, T = z.shape
        # (B, D, T') → (B*T', D)
        flat = z.permute(0, 2, 1).contiguous().view(-1, D)

        # Compute distances: ||z - e||^2 = ||z||^2 - 2*z*e + ||e||^2
        dist = (flat.pow(2).sum(1, keepdim=True)
                - 2.0 * flat @ self.embedding.weight.t()
                + self.embedding.weight.pow(2).sum(1, keepdim=True).t())

        # Nearest codebook entry
        indices = dist.argmin(dim=-1)  # (B*T',)
        z_q = self.embedding(indices)  # (B*T', D)

        # Losses (paper eq. 1)
        # L_vq = ||sg[z] - z_hat||^2  (moves codebook towards encoder output)
        loss_vq = F.mse_loss(z_q, flat.detach())
        # L_cmt = beta * ||z - sg[z_hat]||^2  (moves encoder output towards codebook)
        loss_commit = self.commitment_cost * F.mse_loss(flat, z_q.detach())
        loss = loss_vq + loss_commit

        # Straight-through estimator
        z_q_st = flat + (z_q - flat).detach()
        z_q_st = z_q_st.view(B, T, D).permute(0, 2, 1).contiguous()

        # Perplexity (for monitoring codebook utilization)
        encodings = F.one_hot(indices, self.K).float()
        avg_probs = encodings.mean(0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        return z_q_st, loss, indices.view(B, T), perplexity


# ─────────────────────────────────────────────────────
# Residual Block (from paper: 2 non-causal, non-dilated 1D conv layers)
# ─────────────────────────────────────────────────────
class ResidualBlock(nn.Module):
    """
    Single residual block as described in the TOTEM paper.
    2 non-causal, non-dilated 1D convolutional layers.

    Input channels → residual_hidden_size → block_channels (residual connection).
    """

    def __init__(self, in_channels: int, residual_hidden_size: int = 64):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(in_channels, residual_hidden_size,
                      kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(),
            nn.Conv1d(residual_hidden_size, in_channels,
                      kernel_size=1, stride=1, padding=0, dilation=1),
        )

    def forward(self, x):
        return x + self.block(x)


class ResidualStack(nn.Module):
    """
    Stack of residual blocks.
    Paper: "VQVAE's number of residual layers = 2"
    """

    def __init__(self, in_channels: int, num_residual_layers: int = 2,
                 residual_hidden_size: int = 64):
        super().__init__()
        self.layers = nn.ModuleList([
            ResidualBlock(in_channels, residual_hidden_size)
            for _ in range(num_residual_layers)
        ])
        self.final_relu = nn.ReLU()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.final_relu(x)


# ─────────────────────────────────────────────────────
# Encoder: strided 1D convolutions + residual blocks (F=4)
# ─────────────────────────────────────────────────────
class TOTEMEncoder(nn.Module):
    """
    Encoder from TOTEM paper:
      - Stack of strided 1D convolutions (dilation=1, non-causal)
      - Total compression factor F=4 (two stride-2 convolutions)
      - "residual hidden size = 64, block hidden size = 128"
    """

    def __init__(self, in_channels: int, hidden_dim: int = 128,
                 latent_dim: int = 64, num_residual_layers: int = 2,
                 residual_hidden_size: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            # Strided conv: downsample T → T/2
            nn.Conv1d(in_channels, hidden_dim // 2,
                      kernel_size=4, stride=2, padding=1, dilation=1),
            nn.ReLU(),

            # Strided conv: downsample T/2 → T/4  (total F=4)
            nn.Conv1d(hidden_dim // 2, hidden_dim,
                      kernel_size=4, stride=2, padding=1, dilation=1),
            nn.ReLU(),

            # Non-strided conv (paired with residual blocks)
            nn.Conv1d(hidden_dim, hidden_dim,
                      kernel_size=3, stride=1, padding=1, dilation=1),

            # Residual blocks
            ResidualStack(hidden_dim, num_residual_layers, residual_hidden_size),

            # Project to latent dim D
            nn.Conv1d(hidden_dim, latent_dim,
                      kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x):
        """x: (B, C, T) → (B, D, T/4)"""
        return self.net(x)


# ─────────────────────────────────────────────────────
# Decoder: mirror of encoder with transposed convolutions
# ─────────────────────────────────────────────────────
class TOTEMDecoder(nn.Module):
    """
    Decoder from TOTEM paper (mirror of encoder):
      Project from D → hidden_dim
      ResidualStack
      Conv1d(hidden → hidden, k=3, s=1)
      ConvTranspose1d(hidden → hidden//2, k=4, s=2)  →  T/2
      ConvTranspose1d(hidden//2 → out_ch, k=4, s=2)  →  T
    """

    def __init__(self, out_channels: int, hidden_dim: int = 128,
                 latent_dim: int = 64, num_residual_layers: int = 2,
                 residual_hidden_size: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            # Project from latent dim
            nn.Conv1d(latent_dim, hidden_dim,
                      kernel_size=1, stride=1, padding=0),

            # Residual blocks
            ResidualStack(hidden_dim, num_residual_layers, residual_hidden_size),

            # Non-strided conv
            nn.Conv1d(hidden_dim, hidden_dim,
                      kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(),

            # Transposed conv: upsample T/4 → T/2
            nn.ConvTranspose1d(hidden_dim, hidden_dim // 2,
                               kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            # Transposed conv: upsample T/2 → T
            nn.ConvTranspose1d(hidden_dim // 2, out_channels,
                               kernel_size=4, stride=2, padding=1),
        )

    def forward(self, z_q, target_len=None):
        """
        z_q: (B, D, T')
        target_len: int, desired output length T
        """
        x = self.net(z_q)

        if target_len is not None and x.shape[-1] != target_len:
            x = F.interpolate(x, size=target_len, mode="linear",
                              align_corners=False)
        return x


# ─────────────────────────────────────────────────────
# Full TOTEM VQ-VAE with RevIN
# ─────────────────────────────────────────────────────
class TOTEMVQVAE(nn.Module):
    """
    TOTEM: Time-domain VQ-VAE tokenizer with RevIN.

    From the paper:
      "the use of RevIN allows TOTEM to remain effective by only learning
       a small set of normalized waveforms"

    Pipeline:
      1. RevIN normalize input signal
      2. Encoder: 1D conv → z ∈ R^{T/F × D}
      3. Quantizer: z → ẑ = c_ℓ (nearest codebook entry)
      4. Decoder: ẑ → x̂ (reconstructed signal, still normalized)
      5. RevIN denormalize x̂

    The quantized latents ẑ (continuous vectors, not indices) are passed
    to the downstream model for classification/regression.
    """

    def __init__(self, in_channels=1, hidden_dim=128, latent_dim=64,
                 num_embeddings=512, commitment_cost=0.25,
                 num_residual_layers=2, residual_hidden_size=64,
                 # kept for backward compat:
                 n_multiscale_blocks=None, ema=True):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_embeddings = num_embeddings
        self.num_residual_layers = num_residual_layers
        self.residual_hidden_size = residual_hidden_size

        # RevIN: per-instance normalization (paper Section 3)
        self.revin = RevIN(num_features=in_channels, affine=True)

        self.encoder = TOTEMEncoder(
            in_channels, hidden_dim, latent_dim,
            num_residual_layers, residual_hidden_size)

        # Standard VQ (paper eq. 1), not EMA
        self.quantizer = VectorQuantizer(
            num_embeddings, latent_dim, commitment_cost)

        self.decoder = TOTEMDecoder(
            in_channels, hidden_dim, latent_dim,
            num_residual_layers, residual_hidden_size)

        self.last_perplexity = None
        self.last_indices = None

    def _flatten_channels_if_needed(self, x: torch.Tensor):
        """
        If model is univariate (in_channels=1) and input is multivariate (B,C,T),
        flatten channels into batch: (B,C,T) -> (B*C,1,T).
        Returns:
            x_flat, B, C, flattened(bool)
        """
        if x.ndim != 3:
            raise ValueError(f"Expected x to be (B,C,T), got shape={tuple(x.shape)}")

        B, C, T = x.shape
        if self.in_channels == 1 and C > 1:
            x = x.contiguous().view(B * C, 1, T)
            return x, B, C, True

        if C != self.in_channels:
            raise ValueError(
                f"Input channels ({C}) != model.in_channels ({self.in_channels}). "
                f"For TOTEM paper-style flattening, set model.in_channels=1."
            )
        return x, B, C, False

    def _restore_channels_if_needed(self, x: torch.Tensor, B: int, C: int, flattened: bool):
        """
        Inverse of _flatten_channels_if_needed for decoder outputs.
        (B*C,1,T) -> (B,C,T)
        """
        if flattened:
            T = x.shape[-1]
            x = x.contiguous().view(B, C, T)
        return x

    def encode(self, x):
        """x: (B, C, T) -> z_e"""
        x, _, _, _ = self._flatten_channels_if_needed(x)
        x = self.revin.normalize(x)
        return self.encoder(x)

    def quantize(self, z_e):
        """z_e: (B, D, T') → z_q, vq_loss, indices"""
        z_q, vq_loss, indices, perplexity = self.quantizer(z_e)
        self.last_perplexity = perplexity
        self.last_indices = indices
        return z_q, vq_loss, indices

    def decode(self, z_q, target_len=None, denorm=True, *, B=None, C=None, flattened=False):
        """z_q -> reconstructed signal; restores channels if needed."""
        x = self.decoder(z_q, target_len=target_len)
        if denorm:
            x = self.revin.denormalize(x)
        if B is not None and C is not None:
            x = self._restore_channels_if_needed(x, B=B, C=C, flattened=flattened)
        return x

    def forward_with_norm_loss(self, signal: torch.Tensor, *, use_vq: bool = True):
        """
        Stable training forward:
          - flatten channels if needed (paper-style univariate tokenizer)
          - compute loss in RevIN-normalized space
          - optionally bypass VQ entirely (warmup)

        Returns:
          signal_recon: (B, C, T) denormalized reconstruction
          recon_loss: scalar (MSE in normalized space)
          vq_loss: scalar
          indices: token ids or None (when use_vq=False)
        """
        target_len = signal.shape[-1]

        x_flat, B, C, flattened = self._flatten_channels_if_needed(signal)  # (Bflat,1,T) or (B,C,T)
        x_norm = self.revin.normalize(x_flat)

        z_e = self.encoder(x_norm)

        if use_vq:
            z_q, vq_loss, indices = self.quantize(z_e)
        else:
            z_q = z_e
            vq_loss = x_norm.new_zeros(())
            indices = None

        recon_norm = self.decoder(z_q, target_len=target_len)  # normalized reconstruction
        recon_loss = F.mse_loss(recon_norm, x_norm)

        signal_recon = self.revin.denormalize(recon_norm)
        signal_recon = self._restore_channels_if_needed(signal_recon, B=B, C=C, flattened=flattened)

        return signal_recon, recon_loss, vq_loss, indices

    def forward(self, signal):
        # Default path (with VQ), keeps previous external API
        signal_recon, _, vq_loss, _ = self.forward_with_norm_loss(signal, use_vq=True)
        return signal_recon, vq_loss

    def init_codebook_from_data(self, loader, device, n_batches=50):
        """
        Initialize codebook from encoder outputs (k-means-like).
        Call before training to avoid codebook collapse.
        """
        self.eval()
        latents = []
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= n_batches:
                    break
                signal = batch[0] if isinstance(batch, (list, tuple)) else batch
                signal = signal.to(device, non_blocking=True)
                z_e = self.encode(signal)  # (B, D, T')
                flat = z_e.permute(0, 2, 1).contiguous().view(-1, z_e.shape[1])
                latents.append(flat.cpu())

        latents = torch.cat(latents, dim=0)
        N = latents.shape[0]
        K = self.quantizer.K

        if N < K:
            reps = (K // N) + 1
            latents = latents.repeat(reps, 1)[:K]
            N = K

        # Random subset initialization
        perm = torch.randperm(N)[:K]
        init_embeds = latents[perm].to(device)

        self.quantizer.embedding.weight.data.copy_(init_embeds)

        print(f"[totem] Codebook initialized from {N} encoder outputs "
              f"(embed norm: {init_embeds.norm(dim=1).mean():.4f})")
        self.train()

    @torch.no_grad()
    def tokenize(self, signal):
        """signal: (B, C, T) → token indices (B, L)"""
        _, B, C, flattened = self._flatten_channels_if_needed(signal)
        z_e = self.encode(signal)
        _, _, indices = self.quantize(z_e)  # (Bflat, T')

        if flattened:
            Tp = indices.shape[-1]
            indices = indices.view(B, C, Tp).reshape(B, C * Tp)
        return indices

    @torch.no_grad()
    def encode_quantize(self, signal):
        """
        signal: (B, C, T) -> quantized latents (B, L, D), indices (B, L)
        If multivariate and in_channels=1, L = C * T'.
        """
        _, B, C, flattened = self._flatten_channels_if_needed(signal)
        z_e = self.encode(signal)
        z_q, _, indices = self.quantize(z_e)           # z_q: (Bflat, D, T')
        z_q = z_q.permute(0, 2, 1).contiguous()        # (Bflat, T', D)

        if flattened:
            Tp, D = z_q.shape[1], z_q.shape[2]
            z_q = z_q.view(B, C, Tp, D).reshape(B, C * Tp, D)
            indices = indices.view(B, C, Tp).reshape(B, C * Tp)

        return z_q, indices

    @torch.no_grad()
    def reconstruct(self, signal):
        """Full encode -> quantize -> decode."""
        target_len = signal.shape[-1]
        _, B, C, flattened = self._flatten_channels_if_needed(signal)
        z_e = self.encode(signal)
        z_q, _, _ = self.quantize(z_e)
        return self.decode(
            z_q, target_len=target_len, denorm=True,
            B=B, C=C, flattened=flattened
        )