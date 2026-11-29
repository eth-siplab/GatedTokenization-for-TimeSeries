# Temporal-Scale Sensitivity in Time-Series Tokenization and Scale-Robust Token Estimation by Gated Sum

NeurIPS 2026 · [Paper](https://openreview.net/forum?id=iQ0TBYaLes) 

https://github.com/user-attachments/assets/ce9786e2-44b3-49ff-a7b8-1bbbe6f3892f

## Overview

How does the temporal scale of tokenization affect time-series Transformers?

Tokenizing a time series involves a tradeoff between approximation and estimation. Short temporal windows preserve finer temporal details but provide fewer samples for estimating each token. Longer windows improve estimation stability at the expense of temporal detail.

We study this trade-off and introduce a lightweight tokenizer that combines estimates from different temporal windows through a learned gated sum. The tokenizer operates on a shared temporal grid and can be used without modifying the Transformer backbone.

Across 12 datasets spanning four modalities, we show that this approach improves performance and reduces sensitivity to the choice of temporal scale.

## Gated tokenization

Our tokenizer consists of parallel temporal convolutions with different kernel lengths. Their outputs are combined using learned scalar sigmoid gates, followed by layer normalization. All branches share the same stride.

The tokenizer can be used independently of the training framework in this repository.

```python
import torch
from gated_tokenization.tokenizers import GatedTokenizer

tokenizer = GatedTokenizer(
    n_channel=1,
    dim=64,
    patch_size=4,
    kernels=(9, 17, 33),
)

x = torch.randn(2, 1, 200)
tokens = tokenizer(x)

print(tokens.shape)
# torch.Size([2, 50, 64])
```

The input has shape `(batch, channels, time)` and the output has shape `(batch, tokens, embedding_dim)`.

Here, `patch_size` specifies the stride, while `kernels` specifies the temporal support of each token estimate. The example uses the kernel lengths and stride of our PPG configuration.

The implementation is available in [`gated.py`](gated_tokenization/tokenizers/gated.py) and requires only PyTorch and einops.

```bash
python -m examples.gated_tokenizer
```

## Installation

We use Python 3.11 and PyTorch 2.9.1. Training and checkpoint evaluation require a CUDA-capable GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate

pip install torch==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

## Training

See [dataset preparation](docs/DATASETS.md) for instructions on preparing the datasets used in our experiments.

For example, download the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), extract it into `data/UCI HAR Dataset/`, and run:

```bash
export UCIHAR_RAW_DIR="$PWD/data/UCI HAR Dataset"

torchrun --standalone --nproc-per-node=1 train.py \
    --preset paper \
    --dataset ucihar \
    --method gated
```

The `paper` preset uses the experiment configurations reported in the paper. For UCI HAR, this includes three seeds and five test folds.

To train on another dataset, change the `--dataset` argument after preparing the corresponding data.

## Tokenization methods

The repository includes our gated tokenizer, the tokenization baselines, and the ablations studied in the paper. Select a method using the `--method` argument.

| Method | Description | Argument |
| --- | --- | --- |
| **Gated sum (ours)** | Multiple convolutional estimates with learned gates | `gated` |
| Linear | Non-overlapping patches with linear projection | `linear` |
| Overlapping linear | Overlapping patches with linear projection | `overlap` |
| Equal gates | Convolutional estimates with fixed gates of 0.5 | `equal-gates` |
| Same kernel | Independent convolutional estimates with identical kernel lengths | `same-kernel` |
| Single kernel | A single convolutional estimate followed by layer normalization | `single-kernel` |
| Multilinear | Gated linear estimates with different temporal support | `multilinear` |
| Linear window sweep | Linear tokenization across different patch lengths | `window-sweep` |
| TOTEM | Frozen VQ-VAE codebook with a downstream Transformer | `totem` |

For example, to train the linear baseline:

```bash
torchrun --standalone --nproc-per-node=1 train.py \
    --preset paper \
    --dataset ucihar \
    --method linear
```

The ablations can also be constructed directly using `GatedTokenizer`:

```python
# Fixed equal gates
tokenizer = GatedTokenizer(
    n_channel=1,
    dim=64,
    patch_size=4,
    kernels=(9, 17, 33),
    fixed_equal_gates=True,
)

# Identical temporal support, independent parameters
tokenizer = GatedTokenizer(
    n_channel=1,
    dim=64,
    patch_size=4,
    kernels=(5, 5),
)
```

For the gated, single-kernel, and multilinear tokenizers, `patch_size` denotes the stride. For the linear patch baselines, it denotes the patch length.

## Evaluation

The checkpoint with the lowest validation loss is used for test evaluation.

Training outputs include:

- `results.csv`: per-fold results.
- `summary.json`: results aggregated across seeds.
- `gates.jsonl`: learned gate weights for the gated tokenizer.

To display the results of a completed run:

```bash
python evaluate.py summary "$RUN_DIR"
```

To evaluate a saved checkpoint:

```bash
torchrun --standalone --nproc-per-node=1 evaluate.py checkpoint \
    "$RUN_DIR/checkpoints/best_seed1_td0_P2.pt"
```

Set `RUN_DIR` to the output directory of the corresponding training run.

## Comparison models

Medformer and the TOTEM tokenizer are included in this repository.

For [Kairos](https://github.com/foundation-model-research/Kairos), install the additional dependencies and obtain the upstream implementation:

```bash
pip install -r requirements-kairos.txt

git clone https://github.com/foundation-model-research/Kairos.git models/kairos

git -C models/kairos checkout 25182dcce8eddf5d823baa460db7757071338a16
```

```bash
torchrun --standalone --nproc-per-node=1 train.py \
    --preset paper \
    --dataset ucihar \
    --method kairos
```

The configurations for PathFormer, ScaleFormer, Peri-midFormer, and MTST require their respective study-adapted implementations, which are not included in this repository.

## Synthetic experiments

The synthetic benchmark in Appendix I investigates tokenization at different sampling rates while keeping the temporal duration of each token fixed.

```bash
torchrun --standalone --nproc-per-node=1 \
    --module synthetic.train --profile paper
```

## Citation

If you find this work useful in your research, please cite our paper:

```bibtex
@inproceedings{demirel2026temporalscale,
  title     = {Temporal-Scale Sensitivity in Time-Series Tokenization
               and Scale-Robust Token Estimation by Gated Sum},
  author    = {Demirel, Berken Utku and Holz, Christian},
  booktitle = {The Fortieth Annual Conference on Neural Information
               Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=iQ0TBYaLes}
}
```
