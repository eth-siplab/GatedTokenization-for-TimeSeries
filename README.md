# Temporal-Scale Sensitivity in Time-Series Tokenization and Scale-Robust Token Estimation by Gated Sum

Berken Utku Demirel and Christian Holz · NeurIPS 2026 · [Paper on OpenReview](https://openreview.net/forum?id=iQ0TBYaLes)

Time-series tokenization trades off temporal detail against estimation stability. Short windows retain local changes but contain fewer samples for each token estimate. Long windows stabilize estimation while compressing more variation into each token. Our tokenizer applies temporal convolutions with different kernel sizes on a shared grid. It combines their outputs with learned scalar sigmoid gates, then normalizes the result before passing it to the Transformer. The shared stride determines the number of tokens.

## Installation

Use Python 3.11 and a CUDA-capable GPU for training and checkpoint evaluation. The commands below install PyTorch 2.9.1 with CUDA 12.8.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Train on UCI HAR

Download and extract the UCI HAR Dataset so that `data/UCI HAR Dataset/` contains the `train/` and `test/` directories. The loader builds its per-subject cache on first use. [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Run the gated tokenizer and the linear patch baseline. Both commands use three seeds and five held-out subject folds.

```bash
export UCIHAR_RAW_DIR="$PWD/data/UCI HAR Dataset"

torchrun --standalone --nproc-per-node=1 train.py \
  --preset paper --dataset ucihar --method gated

torchrun --standalone --nproc-per-node=1 train.py \
  --preset paper --dataset ucihar --method linear
```

## Evaluate a checkpoint

Training selects the checkpoint with the lowest validation loss and evaluates it on the test split. Each run writes per-fold metrics to `results.csv` and aggregates them across seeds in `summary.json`. Gated runs also write the learned weights to `gates.jsonl`.

Set `RUN_DIR` to the directory printed by the gated run. The checkpoint below is for seed 1, held-out subject 0, and stride 2.

```bash
python evaluate.py summary "$RUN_DIR"
torchrun --standalone --nproc-per-node=1 evaluate.py checkpoint \
  "$RUN_DIR/checkpoints/best_seed1_td0_P2.pt"
```

## Synthetic benchmark

The smoke profile runs a small experiment from Appendix I. It doubles the sampling rate and patch length in the second condition so that each token covers the same amount of time in both conditions. The signals are generated during the run.

```bash
torchrun --standalone --nproc-per-node=1 --module synthetic.train \
  --profile smoke --num-workers 0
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
