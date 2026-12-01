# Temporal-Scale Sensitivity in Time-Series Tokenization and Scale-Robust Token Estimation by Gated Sum

NeurIPS 2026 · [Paper on OpenReview](https://openreview.net/forum?id=iQ0TBYaLes)

https://github.com/user-attachments/assets/abdd94cb-4a7d-4692-b34f-7ca292c9e426

We study how window length affects time-series tokenization. Short windows capture local changes. Long windows provide more samples for estimation. Inspired by classical multitaper estimation, our **Multitaper** tokenizer uses convolutions of different lengths at each token position. It sums their outputs with learned sigmoid gates and applies layer normalization before the Transformer.

## Use Multitaper

```python
import torch
from gated_tokenization.tokenizers import MultitaperTokenizer

tokenizer = MultitaperTokenizer(n_channel=1, dim=64, patch_size=4, kernels=(9, 17, 33))
signal = torch.randn(2, 1, 200)  # (batch, channels, samples)
tokens = tokenizer(signal)     # (2, 50, 64)
```

Here `patch_size` is the stride. A 200-sample input gives 50 tokens. Run the example on CPU with `python -m examples.multitaper_tokenizer`. [Tokenizer implementation](gated_tokenization/tokenizers/multitaper.py)

## Installation

Training and checkpoint evaluation use Python 3.11 and a CUDA-capable GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Training

Extract UCI HAR to `data/UCI HAR Dataset/` so it contains `train/` and `test/`. Run from the repository root. The preset runs three seeds across five held-out subjects. [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) · [Other datasets](docs/DATASETS.md)

```bash
torchrun --standalone --nproc-per-node=1 train.py \
  --preset paper --dataset ucihar --method multitaper
```

Change `--method` to run a baseline or ablation.

| Method | Flag | Tokenizer |
| --- | --- | --- |
| **Multitaper (ours)** | `--method multitaper` | Different kernel lengths with learned gates |
| Linear | `--method linear` | Linear projection of non-overlapping patches |
| Overlapping linear | `--method overlap` | Linear projection of overlapping patches |
| Fixed equal gates | `--method equal-gates` | Multitaper with every gate fixed at 0.5 |
| Same kernel | `--method same-kernel` | Independent convolutional views of the same length |
| Single kernel | `--method single-kernel` | One convolution followed by layer normalization |
| Multilinear | `--method multilinear` | Gated sum of linear projections over different window lengths |
| Linear window sweep | `--method window-sweep` | Linear baseline at several window lengths |
| TOTEM | `--method totem` | Frozen VQ-VAE codebook |

In Python, pass `fixed_equal_gates=True` for the equal-gate ablation or repeat a kernel length, such as `kernels=(5, 5)`, for the same-kernel ablation.

## Evaluation

Training evaluates the checkpoint with the lowest validation loss on the test set. The run directory contains per-fold metrics in `results.csv`, averages across seeds in `summary.json`, and Multitaper gate weights in `gates.jsonl`.

Set `RUN_DIR` to the directory printed by training. The example checkpoint is from the UCI HAR run above.

```bash
python evaluate.py summary "$RUN_DIR"
torchrun --standalone --nproc-per-node=1 evaluate.py checkpoint \
  "$RUN_DIR/checkpoints/best_seed1_td0_P2.pt"
```

## Baselines

Use `--method medformer` for Medformer. For Kairos, clone the repository at the commit below before training.

```bash
python -m pip install -r requirements-kairos.txt
git clone https://github.com/foundation-model-research/Kairos.git models/kairos
git -C models/kairos checkout 25182dcce8eddf5d823baa460db7757071338a16

torchrun --standalone --nproc-per-node=1 train.py \
  --preset paper --dataset ucihar --method kairos
```

PathFormer, ScaleFormer, Peri-midFormer, and MTST require separate model implementations.

## Synthetic experiment

The Appendix I experiment doubles the sampling rate and patch length together to keep the duration of each token fixed.

```bash
torchrun --standalone --nproc-per-node=1 --module synthetic.train --profile paper
```

## Citation

```bibtex
@inproceedings{demirel2026temporalscale,
  title     = {Temporal-Scale Sensitivity in Time-Series Tokenization and Scale-Robust Token Estimation by Gated Sum},
  author    = {Demirel, Berken Utku and Holz, Christian},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=iQ0TBYaLes}
}
```
````
