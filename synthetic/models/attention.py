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
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # buffer already non-trainable; no need for Variable wrapper
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
#
import torch.nn.functional as F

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
class Attention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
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
    """Appendix I backbone. The published sweep uses the linear patch tokenizer."""
    def __init__(self, n_channel, len_sw, n_classes, dim=128, depth=4, heads=4, mlp_dim=64, dropout=0.1, patch_size=1, patch_size_lift=4, tokenizer="normal"):
        super().__init__()
        assert patch_size >= 1, "patch_size must be >= 1"
        self.patch_size = patch_size
        self.n_channel = n_channel
        self.tokenizer = tokenizer
        if tokenizer == "normal":
            self.patch_to_embedding = nn.Linear(n_channel * patch_size, dim)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "lifted":
            # patching happens after lifting, so patch_size is patch_size_lift
            self.patch_to_embedding = LiftedPatchEmbedding(
                n_channel=n_channel,
                dim=dim,
                patch_size_lift=patch_size_lift,
                lifter=LearnableLiftingStep(n_channel)  # shared lifter
            )
            # tokens are on T/2 for each stream, and we concat 2 streams
            n_tokens_one = ((len_sw // 2) + patch_size_lift - 1) // patch_size_lift
            n_tokens = 2 * n_tokens_one

        # These two prototype branches retain their old keys in this synthetic backbone.
        elif tokenizer in ("legacy_tapered_patches", "multitaper"):
            self.patch_to_embedding = LegacyTaperedPatches(n_channel, dim, patch_size, K=6, learn_tapers=True)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer in ("legacy_averaged_conv", "multikernel"):
            self.patch_to_embedding = LegacyAveragedConvTokenizer(n_channel, dim, patch_size, kernels=(9,17,33), dilations=None)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        else:
            raise ValueError(f"Unknown tokenizer: {tokenizer}")

        self.c_token = nn.Parameter(torch.randn(1, 1, dim))
        self.position = PositionalEncoding(d_model=dim, max_len=n_tokens + 1)
        self.transformer = Transformer(dim, depth, heads, mlp_dim, dropout)
        self.to_c_token = nn.Identity()

    def forward(self, forward_seq):
        B, C, T = forward_seq.shape
        if C != self.n_channel:
            raise ValueError(f"Expected {self.n_channel} channels, got {C}")

        if self.tokenizer == "normal":
            P = self.patch_size
            pad_t = (P - (T % P)) % P
            if pad_t:
                forward_seq = F.pad(forward_seq, (0, pad_t), mode="constant", value=0.0)
            x = rearrange(forward_seq, "b c (n p) -> b n (p c)", p=P)
            x = self.patch_to_embedding(x)

        elif self.tokenizer in ("legacy_tapered_patches", "legacy_averaged_conv", "multitaper", "multikernel", "lifted"):
            x = self.patch_to_embedding(forward_seq)  # already (B,N,dim)

        cls = self.c_token.expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.position(x)
        x = self.transformer(x)
        return self.to_c_token(x[:, 0])

    def extra_loss(self):
        loss = 0.0
        if self.tokenizer in ("legacy_tapered_patches", "multitaper") and hasattr(self.patch_to_embedding, "orth_penalty"):
            loss += 1e-3 * self.patch_to_embedding.orth_penalty()
            
        # Lifting penalty
        if self.tokenizer == "lifted":
            # Access the lifter inside the PatchEmbedding
            lifter = self.patch_to_embedding.lifting
            loss += lifter.get_lifting_loss()
            
        return loss

class LegacyTaperedPatches(nn.Module):
    """
    Input:  x (B,C,T)
    Output: tokens (B,N,dim) where N = ceil(T/patch_size)
    """
    def __init__(self, n_channel, dim=128, patch_size=16, K=6, learn_tapers=False, eps=1e-6):
        super().__init__()
        self.C = n_channel
        self.dim = dim
        self.P = patch_size
        self.K = K
        self.eps = eps

        # shared linear projection like baseline
        self.proj = nn.Linear(n_channel * patch_size, dim, bias=False)

        if learn_tapers:
            g = torch.hann_window(patch_size).unsqueeze(0).repeat(K, 1)
            g = g + 0.01 * torch.randn_like(g)
            self.tapers = nn.Parameter(g)  # (K,P)
        else:
            # fixed diverse tapers (cheap stand-in for DPSS)
            n = torch.arange(patch_size).float()
            base = 0.5 - 0.5 * torch.cos(2 * torch.pi * n / (patch_size - 1))  # Hann
            tapers = [base]
            for k in range(1, K):
                tapers.append(base * torch.cos(torch.pi * k * (n - (patch_size-1)/2) / patch_size))
            self.register_buffer("tapers", torch.stack(tapers, dim=0))  # (K,P)

    def _norm(self, g):
        return g / (g.pow(2).sum(dim=-1, keepdim=True).sqrt() + self.eps)

    def orth_penalty(self):
        # optional: use only if learn_tapers=True
        if not isinstance(self.tapers, nn.Parameter):
            return torch.tensor(0.0, device=self.proj.weight.device)
        g = self._norm(self.tapers)      # (K,P)
        G = g @ g.t()
        I = torch.eye(self.K, device=G.device)
        return (G - I).pow(2).mean()

    def forward(self, x):
        """
        x: (B,C,T)
        returns tokens: (B,N,dim)
        """
        B, C, T = x.shape
        if C != self.C:
            raise ValueError(f"Expected {self.C} channels, got {C}")

        P = self.P
        pad_t = (P - (T % P)) % P
        if pad_t:
            x = F.pad(x, (0, pad_t), value=0.0)
        Tpad = x.shape[-1]
        N = Tpad // P

        # (B,C,Tpad) -> (B,N,C,P)
        patches = x.view(B, C, N, P).permute(0, 2, 1, 3)  # (B,N,C,P)

        g = self._norm(self.tapers).to(patches.dtype)      # (K,P)
        # apply tapers over time dim of patch, broadcast over C
        # (B,N,C,P) -> (B,N,K,C,P)
        tapered = patches.unsqueeze(2) * g.view(1, 1, self.K, 1, P)

        # flatten per view -> (B,N,K,C*P)
        tapered = tapered.reshape(B, N, self.K, C * P)

        # shared proj: (B,N,K,dim)
        z = self.proj(tapered)

        # average tapers -> (B,N,dim)
        return z.mean(dim=2)

#
class LegacyAveragedConvTokenizer(nn.Module):
    """
    Multi-conv views with stride=patch_size -> one token per patch, then average views.
    Input:  (B,C,T)
    Output: (B,N,dim)
    """
    def __init__(self, n_channel, dim=128, patch_size=16, kernels=(9, 17, 33), dilations=None):
        super().__init__()
        self.C = n_channel
        self.dim = dim
        self.P = patch_size

        if dilations is None:
            dilations = [1] * len(kernels)
        assert len(kernels) == len(dilations)

        self.views = nn.ModuleList()
        for k, d in zip(kernels, dilations):
            # padding to roughly preserve alignment; stride collapses to patches
            pad = ((k - 1) * d) // 2
            self.views.append(
                nn.Conv1d(n_channel, dim, kernel_size=k, dilation=d, stride=patch_size, padding=pad, bias=False)
            )

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """
        x: (B,C,T) -> (B,N,dim)
        """
        B, C, T = x.shape
        if C != self.C:
            raise ValueError(f"Expected {self.C} channels, got {C}")

        P = self.P
        pad_t = (P - (T % P)) % P
        if pad_t:
            x = F.pad(x, (0, pad_t), value=0.0)

        outs = []
        for conv in self.views:
            y = conv(x)          # (B,dim,N)
            outs.append(y)

        y = torch.stack(outs, dim=0).mean(dim=0)  # (B,dim,N)
        y = y.transpose(1, 2)                     # (B,N,dim)
        return self.norm(y)


# Preserve the old class paths for whole-model checkpoint loading.
MultiTaperPatchEmbedding = LegacyTaperedPatches
MultiKernelPatchEmbedding = LegacyAveragedConvTokenizer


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
