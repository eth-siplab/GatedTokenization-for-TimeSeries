"""Experimental tokenizers retained for historical checkpoints and configs."""

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat


class LearnableLiftingStep(nn.Module):
    def __init__(self, channels, hidden_mult=1, kernel_size=3):
        super().__init__()
        k = kernel_size
        pad = k // 2
        hidden = channels * hidden_mult

        self.P = nn.Sequential(
            nn.Conv1d(channels, hidden, k, padding=pad, bias=True),
            nn.GELU(),
            nn.Conv1d(hidden, channels, k, padding=pad, bias=True),
        )
        self.U = nn.Sequential(
            nn.Conv1d(channels, hidden, k, padding=pad, bias=True),
            nn.GELU(),
            nn.Conv1d(hidden, channels, k, padding=pad, bias=True),
        )

        self.p_scale = nn.Parameter(torch.tensor(0.01)) # Start small but non-zero
        self.u_scale = nn.Parameter(torch.tensor(0.01))
        
        # For loss calculation
        self.last_detail = None
        self.last_trend = None
        self.last_input = None

    def forward(self, x):
        self.last_input = x
        # x: [B, C, T]
        # Handle odd lengths
        if x.shape[-1] % 2 != 0:
            x = F.pad(x, (0, 1), mode='replicate')
            
        x_even = x[:, :, ::2]
        x_odd  = x[:, :, 1::2]

        pred = self.p_scale * self.P(x_even)
        detail = x_odd - pred

        upd = self.u_scale * self.U(detail)
        trend = x_even + upd
        
        self.last_detail = detail
        self.last_trend = trend
        return trend, detail

    def inverse(self, trend, detail):
        upd = self.u_scale * self.U(detail)
        x_even = trend - upd

        pred = self.p_scale * self.P(x_even)
        x_odd = detail + pred

        B, C, L = x_even.shape
        x_recon = torch.zeros(B, C, L * 2, device=x_even.device, dtype=x_even.dtype)
        x_recon[:, :, ::2] = x_even
        x_recon[:, :, 1::2] = x_odd
        return x_recon

    def get_lifting_loss(self):
        if self.last_detail is None: return 0.0
        
        # 1. Detail Sparsity: Forces P to be a good predictor
        # This is the most important loss for 'lifting'
        l1_detail = torch.mean(torch.abs(self.last_detail))
        
        # 2. Reconstruction Loss: Ensures no info is lost
        recon = self.inverse(self.last_trend, self.last_detail)
        # Match lengths if padded
        recon_loss = F.mse_loss(recon[:, :, :self.last_input.shape[-1]], self.last_input)
        
        # 3. Energy Conservation: sum(in^2) approx sum(trend^2 + detail^2)
        energy_in = torch.mean(self.last_input**2)
        energy_out = torch.mean(self.last_trend**2) + torch.mean(self.last_detail**2)
        energy_loss = F.mse_loss(energy_out, energy_in)

        return 0.1 * l1_detail + 1.0 * recon_loss + 0.01 * energy_loss


class LiftedPatchEmbedding(nn.Module):
    """
    Input:  x (B,C,T)
    Output: tokens (B,N,dim) where N = Nt + Nd and Nt = ceil((T/2)/P), Nd same
    """
    def __init__(self, n_channel, dim, patch_size_lift=4, lifter=None):
        super().__init__()
        self.C = n_channel
        self.dim = dim
        self.P = patch_size_lift

        # use your LearnableLiftingStep
        self.lifting = lifter if lifter is not None else LearnableLiftingStep(n_channel)

        # patch embedding on lifted sequences (trend/detail are length ~T/2)
        self.trend_proj  = nn.Linear(n_channel * patch_size_lift, dim)
        self.detail_proj = nn.Linear(n_channel * patch_size_lift, dim)

    def forward(self, x):
        """
        x: (B,C,T) -> (B,N,dim)
        """
        B, C, T = x.shape
        if C != self.C:
            raise ValueError(f"Expected {self.C} channels, got {C}")

        trend, detail = self.lifting(x)  # both (B,C,T//2) (dropping last if odd)

        # pad lifted length to multiple of P
        def _patchify(z, proj):
            B, C, L = z.shape
            P = self.P
            pad_l = (P - (L % P)) % P
            if pad_l:
                z = F.pad(z, (0, pad_l), value=0.0)
            # (B,C,Lpad) -> (B,N,P*C)
            patches = rearrange(z, "b c (n p) -> b n (p c)", p=P)
            return proj(patches)  # (B,N,dim)

        t_tok = _patchify(trend, self.trend_proj)
        d_tok = _patchify(detail, self.detail_proj)

        # concat streams; transformer will handle mixing
        return torch.cat([t_tok, d_tok], dim=1)


class FFTGatedPatchEmbedding(nn.Module):
    def __init__(self, n_channel, dim=128, patch_size=16, n_experts=4, n_bands=8,
                 top_k=0, gate_hidden=64, eps=1e-8):
        super().__init__()
        self.C = n_channel
        self.P = patch_size
        self.dim = dim
        self.E = n_experts
        self.BANDS = n_bands
        self.top_k = top_k
        self.eps = eps

        in_dim = n_channel * patch_size
        self.experts = nn.ModuleList([nn.Linear(in_dim, dim) for _ in range(n_experts)])

        # Feature Normalization
        gate_in = 5 + n_bands
        self.gate_norm = nn.LayerNorm(gate_in) 
        
        self.gate = nn.Sequential(
            nn.Linear(gate_in, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, n_experts),
        )

        self.logit_scale = nn.Parameter(torch.tensor(0.0))
        
        # Trackers for losses
        self.aux_loss = 0.0
        self.orth_loss = 0.0

    def _fft_features(self, x_patch: torch.Tensor) -> torch.Tensor:
        """
        x_patch: (B,C,N,P) -> feat: (B,N, 5+BANDS)
        """
        X = torch.fft.rfft(x_patch, dim=-1)                         # (B,C,N,F)
        power = (X.real**2 + X.imag**2).mean(dim=1) + self.eps      # (B,N,F)
        Fbins = power.shape[-1]

        # stats
        total = power.sum(dim=-1)                                   # (B,N)
        log_total = total.log()

        rms = (x_patch.pow(2).mean(dim=(1, 3)) + self.eps).sqrt()    # (B,N)
        log_rms = rms.log()

        mid = max(1, Fbins // 2)
        low = power[..., :mid].sum(dim=-1)
        high = power[..., mid:].sum(dim=-1)
        lh_ratio = (low / (high + self.eps)).log()

        freqs = torch.linspace(0.0, 1.0, steps=Fbins, device=power.device).view(1, 1, Fbins)
        centroid = (power * freqs).sum(dim=-1) / total

        flatness = (power.log().mean(dim=-1).exp()) / power.mean(dim=-1)

        stats = torch.stack([log_rms, log_total, lh_ratio, centroid, flatness], dim=-1)  # (B,N,5)

        # adaptive bands padded to BANDS
        bands = power.new_zeros(power.shape[0], power.shape[1], self.BANDS)              # (B,N,BANDS)
        actual = min(self.BANDS, Fbins)
        if actual == 1:
            bands[..., 0] = power[..., 0]
        else:
            edges = torch.linspace(0, Fbins, steps=actual + 1, device=power.device).floor().long()
            edges[-1] = Fbins
            for b in range(actual):
                lo = int(edges[b].item())
                hi = int(edges[b + 1].item())
                if hi <= lo:
                    hi = min(lo + 1, Fbins)
                bands[..., b] = power[..., lo:hi].mean(dim=-1)

        bands = torch.log1p(bands)
        bands = bands / (bands.sum(dim=-1, keepdim=True) + self.eps)

        return torch.cat([stats, bands], dim=-1)  # (B,N,5+BANDS)

    def _topk_sparse(self, logits: torch.Tensor) -> torch.Tensor:
        k = min(self.top_k, logits.shape[-1])
        vals, idx = torch.topk(logits, k=k, dim=-1)
        masked = logits.new_full(logits.shape, float("-inf"))
        masked.scatter_(-1, idx, vals)
        return F.softmax(masked, dim=-1)
    
    def _compute_orth_loss(self):
        # Force experts to learn different bases
        # W: (Experts, Out, In)
        Ws = torch.stack([e.weight for e in self.experts], dim=0) 
        # Flatten to (Experts, Features)
        Ws_flat = Ws.view(self.E, -1)
        # Normalize
        Ws_norm = F.normalize(Ws_flat, p=2, dim=1)
        # Correlation matrix (Experts x Experts)
        corr = torch.matmul(Ws_norm, Ws_norm.t())
        # Minimize off-diagonal elements (Identity is target)
        I = torch.eye(self.E, device=corr.device)
        return torch.mean((corr - I) ** 2)    

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        if C != self.C:
            raise ValueError(f"Expected {self.C} channels, got {C}")

        P = self.P
        N = (T + P - 1) // P
        T_pad = N * P
        if T_pad != T:
            x = F.pad(x, (0, T_pad - T))

        x_patch = x.view(B, C, N, P)

        # Gate Calculation
        feat = self._fft_features(x_patch)
        feat = self.gate_norm(feat)
        logits = self.gate(feat)
        scale = torch.exp(self.logit_scale).clamp(0.1, 10.0)
        logits = logits * scale

        # Softmax or Top-k
        if self.top_k and self.top_k > 0:
            # Simple Top-k implementation
            k = min(self.top_k, self.E)
            top_vals, top_idx = torch.topk(logits, k, dim=-1)
            mask = torch.zeros_like(logits).fill_(float('-inf'))
            mask.scatter_(-1, top_idx, top_vals)
            g = F.softmax(mask, dim=-1)
        else:
            g = F.softmax(logits, dim=-1)

        # 1. Load Balancing Loss (Variance of importance)
        importance = g.sum(dim=(0, 1)) 
        mean_usage = importance.mean()
        var_usage = (importance - mean_usage).pow(2).mean()
        self.aux_loss = var_usage / (mean_usage.pow(2) + 1e-6)

        # 2. Orthogonality Loss (New)
        self.orth_loss = self._compute_orth_loss()

        # Expert Projection
        flat = x_patch.permute(0, 2, 1, 3).contiguous().view(B, N, C * P)
        z = 0.0
        for e, proj in enumerate(self.experts):
            # Weighted sum
            z = z + proj(flat) * g[..., e].unsqueeze(-1)
            
        return z


class LegacyTimeMixingTokenizer(nn.Module):
    """Average learned projections of time-mixed views of a single patch."""

    def __init__(self, n_channel, dim=128, patch_size=16, K=4):
        super().__init__()
        self.C, self.P, self.K, self.dim = n_channel, patch_size, K, dim
        in_dim = n_channel * patch_size

        self.proj = nn.ModuleList([nn.Linear(in_dim, dim) for _ in range(K)])
        # K separate time-mixers: P -> P
        self.win = nn.ModuleList([nn.Linear(patch_size, patch_size, bias=False) for _ in range(K)])

        # init near-identity so you start close to “do nothing”
        for layer in self.win:
            nn.init.eye_(layer.weight)

    def forward(self, x):
        B, C, T = x.shape
        if C != self.C:
            raise ValueError(f"Expected {self.C} channels, got {C}")

        P = self.P
        N = (T + P - 1) // P
        T_pad = N * P
        if T_pad != T:
            x = F.pad(x, (0, T_pad - T))

        x = x.view(B, C, N, P)  # (B,C,N,P)

        z_list = []
        for k in range(self.K):
            # apply P->P mixing on last dim, shared across channels
            xk = self.win[k](x)  # (B,C,N,P)

            # flatten to (B,N,C*P)
            xk = xk.permute(0, 2, 1, 3).contiguous().view(B, N, C * P)

            # project to dim
            zk = self.proj[k](xk)  # (B,N,dim)
            z_list.append(zk)

        z = torch.stack(z_list, dim=2)  # (B,N,K,dim)
        return z.mean(dim=2)            # (B,N,dim)


# Preserve imports and class lookup for trusted historical whole-model files.
MultiTaperPatchEmbedding = LegacyTimeMixingTokenizer
