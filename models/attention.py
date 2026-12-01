import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch.autograd import Variable
import math

# Historical class names remain available for full-model checkpoints.
from gated_tokenization.tokenizers.gated import GatedTokenizer, MultiKernelPatchEmbedding
from gated_tokenization.tokenizers.multitaper import MultitaperTokenizer
from gated_tokenization.tokenizers.legacy import (
    FFTGatedPatchEmbedding,
    LearnableLiftingStep,
    LegacyTimeMixingTokenizer,
    LiftedPatchEmbedding,
    MultiTaperPatchEmbedding,
)
from gated_tokenization.tokenizers.linear import LinearTokenizer, linear_patches
from gated_tokenization.tokenizers.multilinear import MultiLinearPatchEmbedding, MultilinearTokenizer
from gated_tokenization.tokenizers.overlap_linear import OverlappingLinearTokenizer, overlap_patches
from gated_tokenization.tokenizers.single_kernel import SingleKernelPatchEmbedding, SingleKernelTokenizer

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
            self.patch_to_embedding = LinearTokenizer(n_channel, dim, patch_size)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "overlap_linear":
            self.patch_to_embedding = OverlappingLinearTokenizer(n_channel, dim, patch_size, overlap_stride)
            self.patch_stride = self.patch_to_embedding.stride
            n_tokens = self.patch_to_embedding.token_count(len_sw)

        elif tokenizer == "lifted":
            self.patch_to_embedding = LiftedPatchEmbedding(
                n_channel=n_channel,
                dim=dim,
                patch_size_lift=patch_size_lift,
                lifter=LearnableLiftingStep(n_channel)
            )
            n_tokens_one = ((len_sw // 2) + patch_size_lift - 1) // patch_size_lift
            n_tokens = 2 * n_tokens_one

        elif tokenizer == "legacy_time_mixing":
            self.patch_to_embedding = LegacyTimeMixingTokenizer(n_channel, dim=dim, patch_size=patch_size, K=3)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer in ("multitaper", "multikernel"):
            self.patch_to_embedding = MultitaperTokenizer(
                n_channel, dim, patch_size, kernels=(65, 129) if kernels is None else kernels,
                fixed_equal_gates=fixed_equal_gates,
            )
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "multilinear":
            self.patch_to_embedding = MultilinearTokenizer(n_channel=n_channel, dim=dim, patch_size=patch_size)
            n_tokens = (len_sw + patch_size - 1) // patch_size

        elif tokenizer == "kernel":
            self.patch_to_embedding = SingleKernelTokenizer(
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

        # Earlier full-model checkpoints stored plain Linear projections.
        elif type(self.patch_to_embedding) is nn.Linear and self.tokenizer == "normal":
            x = self.patch_to_embedding(linear_patches(forward_seq, self.patch_size))

        elif type(self.patch_to_embedding) is nn.Linear and self.tokenizer == "overlap_linear":
            x = self.patch_to_embedding(overlap_patches(forward_seq, self.patch_size, self.patch_stride))

        elif self.tokenizer in ("normal", "overlap_linear", "multitaper", "multikernel", "legacy_time_mixing",
                                "multilinear", "kernel", "lifted", "fft_moe"):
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
        if self.tokenizer in ("multitaper", "legacy_time_mixing") and hasattr(self.patch_to_embedding, "orth_penalty"):
            loss += 1e-3 * self.patch_to_embedding.orth_penalty()
        if self.tokenizer == "lifted":
            lifter = self.patch_to_embedding.lifting
            loss += lifter.get_lifting_loss()
        if self.tokenizer == "fft_moe":
            loss += 0.1 * self.patch_to_embedding.aux_loss
            loss += 0.01 * self.patch_to_embedding.orth_loss
        # cwt and totem tokenizers have no extra loss (frozen VQ-VAE)
        return loss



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
