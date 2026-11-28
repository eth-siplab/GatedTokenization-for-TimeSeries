import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.autograd import Variable
import math

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

#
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
#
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

#
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

        pe = self._build_pe(max_len=max_len, d_model=d_model)
        self.register_buffer('pe', pe)

    @staticmethod
    def _build_pe(max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x):
        if x.size(1) > self.pe.size(1):
            self.pe = self._build_pe(max_len=x.size(1), d_model=self.d_model).to(self.pe.device)
        x = x + Variable(self.pe[:, :x.size(1)], requires_grad=False).to(dtype=x.dtype)
        return self.dropout(x)

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.):
        super().__init__()
        self.heads = heads
        self.dim_head = dim // heads
        self.scale = self.dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask=None):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)

        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale

        if mask is not None:
            mask = F.pad(mask.flatten(1), (1, 0), value=True)
            assert mask.shape[-1] == dots.shape[-1], 'mask has incorrect dimensions'
            mask = mask[:, None, :] * mask[:, :, None]
            dots.masked_fill_(~mask, float('-inf'))
            del mask

        self.attn = dots.softmax(dim=-1)

        out = torch.einsum('bhij,bhjd->bhid', self.attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, mlp_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Residual(PreNorm(dim, Attention(dim, heads=heads, dropout=dropout))),
                Residual(PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout)))
            ]))

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask)
            x = ff(x)
        return x

class Seq_Transformer(nn.Module):
    def __init__(self, n_channel, len_sw, n_classes, dim=128, depth=4, heads=4, mlp_dim=64, dropout=0.1, patch_size=1, patch_size_lift=4, tokenizer="normal", vqvae=None, kernels=None, overlap_stride=None,
                 fixed_equal_gates=False, single_kernel_size=7):
        super().__init__()
        self.patch_size = patch_size
        self.n_channel = n_channel
        self.tokenizer = tokenizer
        self.patch_stride = patch_size

        if tokenizer == "cwt":
            # CWT VQ-VAE tokenizer: use learned codebook vectors as embedding
            assert vqvae is not None, "vqvae model must be provided for cwt tokenizer"
            self.vqvae = vqvae
            for p in self.vqvae.parameters():
                p.requires_grad = False
            num_embeddings = vqvae.quantizer.K
            codebook_dim = vqvae.quantizer.D
            # Extract codebook weights (handle both nn.Embedding and nn.Parameter)
            cb = vqvae.quantizer.embedding
            if hasattr(cb, 'weight'):
                cb_data = cb.weight.data.clone()
            else:
                cb_data = cb.data.clone()
            # Frozen embedding initialized from VQ-VAE codebook
            self.token_embed = nn.Embedding(num_embeddings, codebook_dim)
            self.token_embed.weight.data.copy_(cb_data)
            self.token_embed.weight.requires_grad = False
            # self.token_embed.weight.requires_grad = True
            # Trainable projection: codebook dim → transformer dim
            self.token_proj = nn.Linear(codebook_dim, dim)
            n_tokens = len_sw // 4 + 4

        elif tokenizer == "totem":
            # TOTEM VQ-VAE tokenizer: same approach
            assert vqvae is not None, "vqvae model must be provided for totem tokenizer"
            self.vqvae = vqvae
            for p in self.vqvae.parameters():
                p.requires_grad = False
            num_embeddings = vqvae.quantizer.K
            codebook_dim = vqvae.quantizer.D
            cb = vqvae.quantizer.embedding
            if hasattr(cb, 'weight'):
                cb_data = cb.weight.data.clone()
            else:
                cb_data = cb.data.clone()
            self.token_embed = nn.Embedding(num_embeddings, codebook_dim)
            self.token_embed.weight.data.copy_(cb_data)
            self.token_embed.weight.requires_grad = False
            # self.token_proj = nn.Linear(codebook_dim, dim)
            self.token_proj = nn.Sequential(
                nn.Linear(codebook_dim, codebook_dim),
                nn.GELU(), # ReLU was also okay
                nn.Linear(codebook_dim, dim)
            )
            n_tokens = len_sw // 4 + 4

        elif tokenizer == "normal":
            self.patch_to_embedding = nn.Linear(n_channel * patch_size, dim)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "overlap_linear":
            self.patch_to_embedding = nn.Linear(n_channel * patch_size, dim)
            self.patch_stride = overlap_stride if overlap_stride is not None else max(1, patch_size // 2)
            n_tokens = ((max(len_sw - patch_size, 0) + self.patch_stride - 1) // self.patch_stride) + 1

        elif tokenizer == "lifted":
            self.patch_to_embedding = LiftedPatchEmbedding(
                n_channel=n_channel,
                dim=dim,
                patch_size_lift=patch_size_lift,
                lifter=LearnableLiftingStep(n_channel)
            )
            n_tokens_one = ((len_sw // 2) + patch_size_lift - 1) // patch_size_lift
            n_tokens = 2 * n_tokens_one

        elif tokenizer == "multitaper":
            self.patch_to_embedding = MultiTaperPatchEmbedding(n_channel, dim=dim, patch_size=patch_size, K=3)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "multikernel":
            self.patch_to_embedding = MultiKernelPatchEmbedding(
                n_channel, dim, patch_size, kernels=(65, 129) if kernels is None else kernels
            )
            self.patch_to_embedding.use_fixed_equal_gates = fixed_equal_gates
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "multilinear":
            self.patch_to_embedding = MultiLinearPatchEmbedding(n_channel=n_channel, dim=dim, patch_size=patch_size)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "kernel":
            self.patch_to_embedding = SingleKernelPatchEmbedding(
                n_channel=n_channel, dim=dim, patch_size=patch_size, kernel_size=single_kernel_size, dilation=1
            )
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "fft_moe":
            self.patch_to_embedding = FFTGatedPatchEmbedding(
                n_channel=n_channel, dim=dim, patch_size=patch_size,
                n_experts=4, n_bands=8, top_k=2
            )
            n_tokens = (len_sw + patch_size - 1) // patch_size

        else:
            raise ValueError(f"Unknown tokenizer: {tokenizer}")

        self.c_token = nn.Parameter(torch.randn(1, 1, dim))

        self.use_fft_token = tokenizer == "cwt"
        if self.use_fft_token:
            fft_features = n_channel * ((len_sw // 2) + 1)
            self.fft_proj = nn.Sequential(
                nn.Linear(fft_features, dim+64),
                nn.GELU(), # ReLU was okay
                # nn.LayerNorm(dim),
                nn.Linear(dim+64, dim)
            )

        n_special_tokens = 1 + int(self.use_fft_token)  # CLS + optional FFT token
        self.position = PositionalEncoding(d_model=dim, max_len=n_tokens + n_special_tokens)
        self.transformer = Transformer(dim, depth, heads, mlp_dim, dropout)
        self.to_c_token = nn.Identity()

    def forward(self, forward_seq):
        B, C, T = forward_seq.shape
        if C != self.n_channel:
            raise ValueError(f"Expected {self.n_channel} channels, got {C}")
        
        if self.use_fft_token:
            fft_complex = torch.fft.rfft(forward_seq, dim=-1)
            fft_mag = torch.abs(fft_complex)
            
            # Flatten channels and frequencies: (B, C * F)
            fft_mag = fft_mag.view(B, -1)
            fft_token = self.fft_proj(fft_mag).unsqueeze(1)

        if self.tokenizer == "cwt":
            with torch.no_grad():
                self.vqvae.eval()
                if C > 1:
                    x_enc = forward_seq.mean(dim=1, keepdim=True)
                else:
                    x_enc = forward_seq
                indices = self.vqvae.tokenize(x_enc)  # (B, T')
                # z_q, _ = self.vqvae.encode_quantize(x_enc)  # (B, T', D)
                # z_e = self.vqvae.encode(x_enc).permute(0, 2, 1)  # (B, T', D)
            # import pdb; pdb.set_trace();
            # Codebook lookup (frozen) → trainable projection
            x = self.token_embed(indices)   # (B, T', codebook_dim)
            # x = self.token_proj(z_q)
            # x = self.token_proj(z_e)        
            x = self.token_proj(x)          # (B, T', dim)

        elif self.tokenizer == "totem":
            with torch.no_grad():
                self.vqvae.eval()
                if C > 1:
                    x_enc = forward_seq.mean(dim=1, keepdim=True)
                else:
                    x_enc = forward_seq
                indices = self.vqvae.tokenize(x_enc)  # (B, T')
            # Codebook lookup (frozen) → trainable projection
            x = self.token_embed(indices)   # (B, T', codebook_dim)
            x = self.token_proj(x)          # (B, T', dim)

        elif self.tokenizer == "normal":
            P = self.patch_size
            pad_t = (P - (T % P)) % P
            if pad_t:
                forward_seq = F.pad(forward_seq, (0, pad_t), mode="constant", value=0.0)
            x = rearrange(forward_seq, "b c (n p) -> b n (p c)", p=P)
            x = self.patch_to_embedding(x)

        elif self.tokenizer == "overlap_linear":
            P = self.patch_size
            S = self.patch_stride
            n_tokens = ((max(T - P, 0) + S - 1) // S) + 1
            target_len = (n_tokens - 1) * S + P
            pad_t = max(0, target_len - T)
            if pad_t:
                forward_seq = F.pad(forward_seq, (0, pad_t), mode="constant", value=0.0)
            x = forward_seq.unfold(dimension=-1, size=P, step=S)  # (B, C, N, P)
            x = rearrange(x, "b c n p -> b n (p c)")
            x = self.patch_to_embedding(x)

        elif self.tokenizer in ("multitaper", "multikernel", "multilinear", "kernel", "lifted", "fft_moe"):
            x = self.patch_to_embedding(forward_seq)

        else:
            raise ValueError(f"Unknown tokenizer: {self.tokenizer}")

        cls = self.c_token.expand(B, 1, -1)

        if self.use_fft_token:
            # Sequence: [CLS, FFT_Global_Token, CWT_Local_Tokens...]
            x = torch.cat([cls, fft_token, x], dim=1)
        else:
            x = torch.cat([cls, x], dim=1)

        # x = torch.cat([cls, x], dim=1)
        x = self.position(x)
        x = self.transformer(x)
        return self.to_c_token(x[:, 0])

    def extra_loss(self):
        loss = 0.0
        if self.tokenizer == "multitaper" and hasattr(self, "patch_to_embedding") and hasattr(self.patch_to_embedding, "orth_penalty"):
            loss += 1e-3 * self.patch_to_embedding.orth_penalty()
        if self.tokenizer == "lifted":
            lifter = self.patch_to_embedding.lifting
            loss += lifter.get_lifting_loss()
        if self.tokenizer == "fft_moe":
            loss += 0.1 * self.patch_to_embedding.aux_loss
            loss += 0.01 * self.patch_to_embedding.orth_loss
        # cwt and totem tokenizers have no extra loss (frozen VQ-VAE)
        return loss

#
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
#
class MultiTaperPatchEmbedding(nn.Module):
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

class MultiKernelPatchEmbedding(nn.Module):
    """
    Multi-conv views with stride=patch_size -> one token per patch.
    Input:  (B, C, T)
    Output: (B, N, dim)
    """
    def __init__(self, n_channel, dim=128, patch_size=16, kernels=(9, 17, 33), dilations=None):
        super().__init__()
        self.C = n_channel
        self.dim = dim
        self.P = patch_size
        self.kernels = tuple(int(k) for k in kernels)
        self.use_fixed_equal_gates = False # If True, ignore learned gates and use equal weighting
        self.fixed_gate_value = 0.5

        if dilations is None:
            dilations = [1] * len(kernels)
        assert len(kernels) == len(dilations)
        self.dilations = tuple(int(d) for d in dilations)

        self.views = nn.ModuleList()
        
        # Calculate how many dimensions each kernel gets
        out_dim = dim  # If averaging/adding, each kernel computes the full 'dim'

        for k, d in zip(kernels, dilations):
            assert k % 2 != 0, f"Kernel size {k} must be odd for symmetric padding!"
            # padding to preserve alignment; stride collapses to patches
            pad = ((k - 1) * d) // 2
            
            self.views.append(
                nn.Conv1d(n_channel, out_dim, kernel_size=k, dilation=d, stride=patch_size, padding=pad, bias=False)
            )
        self.view_gates = nn.Parameter(torch.zeros(len(kernels)))
        # self.view_gates = nn.Parameter(torch.zeros(len(kernels), dim, 1))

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
            # F.pad with a 2-tuple pads only the last dimension (Time) by (left, right)
            # x = F.pad(x, (0, pad_t), value=0.0)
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

        # merged = sum(0.5 * outs[i] for i in range(len(outs)))

        # merged = sum(w[i] * outs[i] for i in range(len(outs)))

        # merged = torch.stack(outs, dim=0).sum(dim=0)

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

class MultiLinearPatchEmbedding(nn.Module):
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

class SingleKernelPatchEmbedding(nn.Module):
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

class _Seq_Transformer(nn.Module): # the transformer used in TS-TCC: without positional encoding
    def __init__(self, patch_size, dim=128, depth=4, heads=4, mlp_dim=64, dropout=0.1):
        super().__init__()
        self.patch_to_embedding = nn.Linear(patch_size, dim)
        self.c_token = nn.Parameter(torch.randn(1, 1, dim))
        self.transformer = Transformer(dim, depth, heads, mlp_dim, dropout)
        self.to_c_token = nn.Identity()

    def forward(self, forward_seq):
        x = self.patch_to_embedding(forward_seq)
        b, n, _ = x.shape
        c_tokens = repeat(self.c_token, '() n d -> b n d', b=b)
        x = torch.cat((c_tokens, x), dim=1)
        x = self.transformer(x)
        c_t = self.to_c_token(x[:, 0])
        return c_t
