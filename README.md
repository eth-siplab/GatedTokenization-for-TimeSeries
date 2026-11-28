# Temporal-Scale Sensitivity in Time-Series Tokenization and Scale-Robust Token Estimation by Gated Sum

Berken Utku Demirel and Christian Holz · NeurIPS 2026 · [Publication listing](https://siplab.org/publications)

Window length controls a tradeoff in time-series tokenization. Short windows can track local changes but provide fewer samples for each estimate. Long windows stabilize estimation while asking each token to summarize more variation. The paper's multitaper-inspired tokenizer applies multiple temporal convolutional views on a common grid, weights each view with a learned scalar sigmoid gate, and sums the views before layer normalization and the Transformer encoder. The number of temporal tokens is set by the shared stride.

The supervised runner covers PPG heart-rate estimation, IMU activity recognition, ECG classification, and EEG sleep staging. [Dataset preparation](docs/DATASETS.md) lists every paper dataset, including the recovered input formats and missing preprocessing. [Reproduction notes](docs/REPRODUCTION.md) describe the configurations, archived matches, and known differences from the paper.

## Installation

Use Python 3.11 and a CUDA-capable GPU for training and checkpoint evaluation. The release was smoke-tested with PyTorch 2.9.1 and CUDA 12.8.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Train and evaluate

After preparing the data, select a dataset and a method. The example uses the three reported seeds and all five UCIHAR target domains.

```bash
export UCIHAR_RAW_DIR="$PWD/data/UCI HAR Dataset"

torchrun --standalone --nproc-per-node=1 train.py \
  --preset paper --dataset ucihar --method gated

torchrun --standalone --nproc-per-node=1 train.py \
  --config configs/recovered/ucihar-linear.json
```

Each run records its configuration in `config.json`, split-level validation and test metrics in `results.csv`, and seed-level aggregates in `summary.json`. Gated runs also record the best-checkpoint gate weights in `gates.jsonl`. The runner checkpoints the model with the best validation loss and evaluates it on the test split. To repeat evaluation or summarize an existing run, set `RUN_DIR` to the output directory printed by training.

```bash
python evaluate.py summary "$RUN_DIR"
torchrun --standalone --nproc-per-node=1 evaluate.py checkpoint \
  "$RUN_DIR/checkpoints/best_seed1_td0_P2.pt"
```

Appendix I has a dataset-free smoke command. The smoke profile trains and evaluates one matched-temporal-support A/B pair.

```bash
torchrun --standalone --nproc-per-node=1 --module synthetic.train \
  --profile smoke --num-workers 0
```

## Citation

```bibtex
@inproceedings{demirel2026temporalscale,
  title     = {Temporal-Scale Sensitivity in Time-Series Tokenization and Scale-Robust Token Estimation by Gated Sum},
  author    = {Demirel, Berken Utku and Holz, Christian},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
