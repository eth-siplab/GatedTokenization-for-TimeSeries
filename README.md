# Temporal-Scale Sensitivity in Time-Series Tokenization and Scale-Robust Token Estimation by Gated Sum

NeurIPS 2026 · [Paper on OpenReview](https://openreview.net/forum?id=iQ0TBYaLes)

Time-series tokenization trades off temporal detail against estimation stability. Short windows retain local changes but contain fewer samples for each token estimate. Long windows stabilize estimation while compressing more variation into each token. The paper proposes **learning-based Multitaper**. Classical multitaper estimation combines estimates from several fixed tapers. Our tokenizer takes the same idea of combining views and learns temporal convolutions with different kernel sizes on a shared grid. It sums the views with learned scalar sigmoid gates, then applies layer normalization before passing the tokens to the Transformer. The shared stride determines the number of tokens.

## Use the Multitaper tokenizer

The standalone tokenizer lives in [`gated_tokenization/tokenizers/multitaper.py`](gated_tokenization/tokenizers/multitaper.py). It takes a tensor shaped `(batch, channels, time)` and returns `(batch, tokens, embedding_dim)`. The example uses the PPG preset's kernel lengths and stride. It runs on CPU and needs only PyTorch and einops.

```python
import torch
from gated_tokenization.tokenizers import MultitaperTokenizer

tokenizer = MultitaperTokenizer(n_channel=1, dim=64, patch_size=4, kernels=(9, 17, 33))
signal = torch.randn(2, 1, 200)
tokens = tokenizer(signal)
print(tokens.shape)  # torch.Size([2, 50, 64])
```

Run the same example with `python -m examples.multitaper_tokenizer`. In the Multitaper, single-kernel, and multilinear tokenizers, `patch_size` is the shared stride. For the two linear patch baselines it is the patch length.

## Installation

Use Python 3.11 and a CUDA-capable GPU for training and checkpoint evaluation. The commands below install PyTorch 2.9.1 with CUDA 12.8.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Train and compare tokenizers

For the UCI HAR example, extract the dataset so `data/UCI HAR Dataset/` contains `train/` and `test/`. The loader builds its per-subject cache on first use. [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Set up the command below from the repository root. The paper presets use three seeds and all five UCI HAR test folds. To run on another dataset, prepare the files and change `DATASET`. [Dataset preparation](docs/DATASETS.md)

```bash
export UCIHAR_RAW_DIR="$PWD/data/UCI HAR Dataset"
DATASET=ucihar
train_tokens() {
  torchrun --standalone --nproc-per-node=1 train.py \
    --preset paper --dataset "$DATASET" "$@"
}
train_tokens --method multitaper
```

| Method | Token formation | Training command |
| --- | --- | --- |
| **Multitaper (ours)** | Convolutional views with different kernel lengths, combined by a learned gated sum | `train_tokens --method multitaper` |
| Linear | Non-overlapping patches followed by a linear projection | `train_tokens --method linear` |
| Overlapping linear | Strided, overlapping patches followed by a linear projection | `train_tokens --method overlap` |
| Fixed equal gates | The Multitaper convolutional views with each weight fixed at 0.5 | `train_tokens --method equal-gates` |
| Same kernel | Independent convolutional views with the same kernel length and learned gates | `train_tokens --method same-kernel` |
| Single kernel | One convolutional view followed by layer normalization | `train_tokens --method single-kernel` |
| Multilinear | Gated linear projections of different context lengths on a shared grid | `train_tokens --method multilinear` |
| Linear window sweep | Repeats the linear baseline over the dataset's configured patch lengths | `train_tokens --method window-sweep` |
| TOTEM | Frozen VQ-VAE codebook with a downstream Transformer | `train_tokens --method totem` |

For standalone ablations, pass `fixed_equal_gates=True` for fixed weights or repeat a kernel length, for example `kernels=(5, 5)`, for independently parameterized views with the same temporal support.

### Compatibility with earlier runs

`GatedTokenizer`, `--method gated`, and `--tokenizer multikernel` remain aliases for the paper's Multitaper tokenizer. To run the older time-mixing prototype directly, use `--tokenizer legacy_time_mixing`. The loader preserves that prototype for older saved runs whose tokenizer key was `multitaper`. New run files record the naming version automatically. For a handwritten run config that uses the new meaning of `"tokenizer": "multitaper"`, include `"tokenizer_naming_version": 2`.

## Evaluate a checkpoint

Training selects the checkpoint with the lowest validation loss and evaluates it on the test split. Each run writes per-fold metrics to `results.csv` and aggregates them across seeds in `summary.json`. Multitaper runs also write the gate weights to `gates.jsonl`.

Set `RUN_DIR` to the directory printed by the Multitaper run. The checkpoint below is for seed 1, held-out subject 0, and stride 2.

```bash
python evaluate.py summary "$RUN_DIR"
torchrun --standalone --nproc-per-node=1 evaluate.py checkpoint \
  "$RUN_DIR/checkpoints/best_seed1_td0_P2.pt"
```

## Comparison backbones

The repository includes Medformer and the TOTEM tokenizer. The Kairos adapter uses the upstream source checkout. To set it up, run the following commands. [Kairos](https://github.com/foundation-model-research/Kairos)

```bash
python -m pip install -r requirements-kairos.txt
git clone https://github.com/foundation-model-research/Kairos.git models/kairos
git -C models/kairos checkout 25182dcce8eddf5d823baa460db7757071338a16
train_tokens --method kairos
```

PathFormer, ScaleFormer, Peri-midFormer, and MTST configs require the corresponding study-adapted models supplied separately.

## Synthetic benchmark

Appendix I compares tokenization at two sampling rates. The second condition doubles both the sampling rate and the patch length, keeping the duration of each token fixed.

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
