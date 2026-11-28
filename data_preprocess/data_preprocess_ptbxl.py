"""
PTB-XL (NPZ shards) loader - 5 diagnostic superclasses, multi-label.

Assumes you already converted raw PTB-XL into per-record NPZ files with:
  - ecg:  (12, T)  float16/float32
  - y:    (5,)     multi-hot uint8/float
  - fold: int      1..10  (PTB-XL strat_fold)

Recommended split:
  Train folds 1-8
  Val   fold 9
  Test  fold 10

Returns exactly like your ieeebig "subject_val" case:
  source_loaders (list with one DataLoader), val_loader, target_loader

Notes:
  - Use BCEWithLogitsLoss (model outputs [B,5] logits)
  - Metrics typically AUROC/AUPRC (macro)
"""

import os
import glob
from functools import lru_cache
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from data_preprocess.base_loader import base_loader  # keep your style


# -----------------------------
# Config
# -----------------------------
DEFAULT_PTBXL_NPZ_DIR = os.environ.get("PTBXL_NPZ_DIR", "data/ptbxl/npz")
DEFAULT_PATTERN = "*.npz"

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]  # y is (5,)


def _list_npz_files(npz_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(npz_dir, DEFAULT_PATTERN)))
    if not files:
        raise FileNotFoundError(f"No PTB-XL NPZ files found in {npz_dir!r} (pattern {DEFAULT_PATTERN!r}).")
    return files


@lru_cache(maxsize=None)
def _load_npz(path: str):
    z = np.load(path, allow_pickle=True)
    # ecg: (12, T), y: (5,), fold: scalar
    return z["ecg"], z["y"], int(z["fold"])


def load_domain_data(domain_idx: int, files: List[str]):
    """
    domain_idx maps to PTB-XL fold in {1..10} (or accept 0..9 -> +1).
    returns:
      X: np.ndarray (N, 12, T)
      y: np.ndarray (N, 5)
    """
    fold = int(domain_idx)
    if 0 <= fold <= 9:
        fold += 1
    fold = max(1, min(10, fold))

    xs, ys = [], []
    for p in files:
        ecg, y, f = _load_npz(p)
        if int(f) != fold:
            continue
        xs.append(ecg.astype(np.float32, copy=False))
        ys.append(np.asarray(y, dtype=np.float32).reshape(-1))

    if not xs:
        # empty fold (shouldn't happen if your conversion is correct)
        X = np.zeros((0, 12, 1), dtype=np.float32)
        Y = np.zeros((0, len(SUPERCLASSES)), dtype=np.float32)
        return X, Y

    # variable length T shouldn't happen if you kept a fixed fs + fixed duration
    # but if it does, you'll need cropping/padding. Here we assume fixed T.
    X = np.stack(xs, axis=0)  # (N, 12, T)
    Y = np.stack(ys, axis=0)  # (N, 5)
    return X, Y


class data_loader_ptbxl(base_loader):
    """
    Sample:
      ecg: (12, T) float
    Target:
      y:   (5,) multi-hot float (for BCEWithLogitsLoss)
    """
    def __init__(self, samples, labels, args, znorm: bool = False):
        super().__init__(samples, labels, args)
        self.znorm = bool(znorm)

    def __getitem__(self, index):
        x = np.asarray(self.samples[index], dtype=np.float32)  # (12, T)
        y = np.asarray(self.labels[index], dtype=np.float32).reshape(-1)  # (5,)

        # optional per-lead z-norm
        if self.znorm:
            m = np.mean(x, axis=1, keepdims=True)
            s = np.std(x, axis=1, keepdims=True)
            s = np.where(np.isfinite(s) & (s > 1e-6), s, 1.0)
            x = (x - m) / s

        x = torch.from_numpy(x).float()              # (12, T)
        y = torch.from_numpy(y).float()              # (5,)
        return x, y


def _split_indices(n: int, split_ratio: float = 0.10, seed: int = 1234):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = max(1, int(round(n * split_ratio)))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    if train_idx.size == 0:
        train_idx, val_idx = val_idx, train_idx
    return train_idx, val_idx


def prep_domains_ptbxl_subject_sp(args):
    """
    Mimics your ieeebig 'subject_val' pattern:
      - source domains = train folds (1..8)
      - val domain = fold 9
      - target domain = fold 10
    Returns:
      source_loaders (list), val_loader, target_loader
    """
    npz_dir = getattr(args, "ptbxl_npz_dir", DEFAULT_PTBXL_NPZ_DIR)
    files = _list_npz_files(npz_dir)

    batch_size = int(getattr(args, "batch_size", 64))
    num_workers = int(getattr(args, "num_workers", 0))
    znorm = bool(getattr(args, "ptbxl_znorm", False))

    # --- Train folds 1..8 (as one big source set) ---
    Xs, Ys = [], []
    for fold in range(1, 9):
        Xf, Yf = load_domain_data(fold, files)
        if len(Xf) == 0:
            continue
        Xs.append(Xf)
        Ys.append(Yf)

    X_trainval = np.concatenate(Xs, axis=0)
    Y_trainval = np.concatenate(Ys, axis=0)

    # Optional extra split inside train folds (if you want it)
    # Most PTB-XL papers just use fold 9 as val, so default is NO extra split.
    # If you set args.split_ratio_extra_trainval > 0, we'll create a small internal val too.
    extra_val_ratio = float(getattr(args, "split_ratio_extra_trainval", 0.0))
    if extra_val_ratio > 0:
        tr_idx, _va_idx = _split_indices(len(X_trainval), split_ratio=extra_val_ratio, seed=1234)
        X_train = X_trainval[tr_idx]
        Y_train = Y_trainval[tr_idx]
    else:
        X_train, Y_train = X_trainval, Y_trainval

    train_ds = data_loader_ptbxl(X_train, Y_train, args, znorm=znorm)
    source_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
    )
    source_loaders = [source_loader]

    # --- Val fold 9 ---
    Xv, Yv = load_domain_data(9, files)
    val_ds = data_loader_ptbxl(Xv, Yv, args, znorm=znorm)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
    )

    # --- Test fold 10 ---
    Xt, Yt = load_domain_data(10, files)
    test_ds = data_loader_ptbxl(Xt, Yt, args, znorm=znorm)
    target_loader = DataLoader(
        test_ds,
        batch_size=512,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
    )

    return source_loaders, val_loader, target_loader


def prep_ptbxl(args):
    if getattr(args, "cases", "") == "subject_val":
        return prep_domains_ptbxl_subject_sp(args)
    else:
        return "Error! Unknown args.cases!\n"
