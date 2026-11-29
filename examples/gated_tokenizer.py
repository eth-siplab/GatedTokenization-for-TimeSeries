"""Run with python -m examples.gated_tokenizer from the repository root."""

import torch

from gated_tokenization.tokenizers.gated import GatedTokenizer


def main():
    tokenizer = GatedTokenizer(n_channel=1, dim=64, patch_size=4, kernels=(9, 17, 33))
    signal = torch.randn(2, 1, 200)
    tokens = tokenizer(signal)
    print(tokens.shape)  # torch.Size([2, 50, 64])


if __name__ == "__main__":
    main()
