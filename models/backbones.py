import torch
from torch import nn
from .attention import *

class Transformer(nn.Module):
    def __init__(self, n_channels, len_sw, n_classes, dim=128, depth=4, heads=4, mlp_dim=64, dropout=0.1, backbone=True, patch_size=1, tokenizer="normal", vqvae=None, **tokenizer_options):
        super(Transformer, self).__init__()

        self.backbone = backbone
        self.out_dim = dim

        self.transformer = Seq_Transformer(n_channel=n_channels, len_sw=len_sw, n_classes=n_classes, dim=dim, depth=depth, heads=heads, mlp_dim=mlp_dim, dropout=dropout, patch_size=patch_size, tokenizer=tokenizer, vqvae=vqvae, **tokenizer_options)
        if backbone == False:
            self.classifier = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.transformer(x)
        if self.backbone:
            return None, x
        else:
            out = self.classifier(x)
            return out, x
    
    # expose auxiliary tokenizer losses (fft_moe / lifted / multitaper)
    def extra_loss(self):
        if hasattr(self.transformer, "extra_loss") and callable(self.transformer.extra_loss):
            return self.transformer.extra_loss()
        return torch.tensor(0.0, device=next(self.parameters()).device)

class Classifier(nn.Module):
    def __init__(self, bb_dim, n_classes):
        super(Classifier, self).__init__()

        self.classifier = nn.Linear(bb_dim, n_classes)
        self.activation = nn.ReLU()

    def forward(self, x):
        out = self.classifier(x)

        return out