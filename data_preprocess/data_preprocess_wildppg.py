"""
WildPPG (seg_*.npz) -> PPG-only HR classification loader.

- Loads per-subject NPZ shards via subject index (domain_idx) and caches in memory
- Uses only: ppg (nW, W) and ibi_ecg_ms (nW,) object-arrays
- Label: mean IBI(ms) -> BPM = 60000/IBI -> class in [0..(hr_max-hr_min)]
- 5-fold subject split via args.target_domain in {'0','1','2','3','4'} (same as original)
- Returns: [source_loader], val_loader, target_loader
"""

import os
import glob
from functools import lru_cache
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# -----------------------------
# Config
# -----------------------------
DEFAULT_WILD_DIR = os.environ.get("WILD_NPZ_DIR", "data/wildppg/ppg25")
DEFAULT_PATTERN = "seg_*.npz"

DEFAULT_HR_MIN = 30
DEFAULT_HR_MAX = 209


# -----------------------------
# Subject file access (same style as your original)
# -----------------------------
NPZ_DIR = DEFAULT_WILD_DIR
SUBJ_FILES = sorted(glob.glob(os.path.join(NPZ_DIR, DEFAULT_PATTERN)))

def _path_for_idx(idx: int) -> str:
    return SUBJ_FILES[int(idx)]

@lru_cache(maxsize=None)
def _load_npz(idx: int):
    path = _path_for_idx(idx)
    z = np.load(path, allow_pickle=True)
    # we only use these two keys
    return z["ppg"], z["ibi_ecg_ms"]

def load_domain_data(domain_idx: int):
    i = int(domain_idx)
    ppg, ibi = _load_npz(i)
    return ppg, ibi


# -----------------------------
# Label + signal helpers
# -----------------------------
def _znorm_1d(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x.astype(np.float32)
    m = float(np.mean(x))
    s = float(np.std(x))
    if (not np.isfinite(s)) or s <= eps:
        s = 1.0
    return ((x - m) / s).astype(np.float32)

def _clean_ibi_entry(x) -> Optional[np.ndarray]:
    if x is None:
        return None
    a = np.asarray(x, dtype=np.float32).ravel()
    a = a[np.isfinite(a)]
    return a if a.size else None

def _mean_ibi_ms(ibi_entry) -> float:
    ibi = _clean_ibi_entry(ibi_entry)
    if ibi is None:
        return float("nan")
    return float(np.nanmean(ibi))

def _bpm_from_ibi_ms(ibi_ms: float) -> float:
    if (not np.isfinite(ibi_ms)) or ibi_ms <= 0:
        return float("nan")
    return float(60000.0 / ibi_ms)

def _bpm_to_class(bpm: float, hr_min: int, hr_max: int) -> Optional[int]:
    if not np.isfinite(bpm):
        return None
    bpm_i = int(np.rint(bpm))
    if bpm_i < hr_min or bpm_i > hr_max:
        return None
    return int(bpm_i - hr_min)


# -----------------------------
# Split helpers (same fold mapping as original)
# -----------------------------
def _split_indices(n: int, split_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = int(round(n * split_ratio))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return train_idx, val_idx

def _resolve_target_list(target_domain, n_subjects: int) -> List[int]:
    if isinstance(target_domain, (list, tuple, np.ndarray)):
        return [int(x) for x in target_domain]
    if isinstance(target_domain, int):
        target_domain = str(target_domain)
    if isinstance(target_domain, str):
        folds = {
            '0': [0, 1, 2, 3],
            '1': [4, 5, 6],
            '2': [7, 8, 9],
            '3': [10, 11, 12],
            '4': [13, 14, 15],
        }
        if target_domain not in folds:
            raise ValueError(f"unknown fold id: {target_domain}")
        return [s for s in folds[target_domain] if 0 <= s < n_subjects]
    raise ValueError(f"unsupported target_domain type: {type(target_domain)}")


# -----------------------------
# Concat across subjects (PPG + IBI only)
# -----------------------------
def _concat_subjects(id_list: List[int]):
    x_all = None
    y_all = np.array([], dtype=object)
    for sid in id_list:
        x, y = load_domain_data(sid)  # x:(nW,W), y:(nW,) object
        x = x.reshape((-1, x.shape[-1]))
        y = np.asarray(y, dtype=object)

        x_all = np.concatenate([x_all, x], axis=0) if x_all is not None else x
        y_all = np.concatenate([y_all, y], axis=0) if y_all.size else y
    return x_all, y_all


# -----------------------------
# Dataset: PPG -> HR class
# -----------------------------
class WildPPGHRDataset(Dataset):
    """
    Returns:
      x: torch.float32, (1, W)  z-normed PPG
      y: torch.int64, class in [0..(hr_max-hr_min)]
    """
    def __init__(self, x_ppg: np.ndarray, ibi_obj: np.ndarray, hr_min: int, hr_max: int):
        self.hr_min = int(hr_min)
        self.hr_max = int(hr_max)

        keep: List[int] = []
        y_cls: List[int] = []

        for i in range(len(ibi_obj)):
            pw = np.asarray(x_ppg[i])
            if pw.size == 0 or (not np.isfinite(pw).all()):
                continue
            if float(np.std(pw)) == 0.0:
                continue

            ibi_ms = _mean_ibi_ms(ibi_obj[i])
            bpm = _bpm_from_ibi_ms(ibi_ms)
            c = _bpm_to_class(bpm, self.hr_min, self.hr_max)
            if c is None:
                continue

            keep.append(i)
            y_cls.append(int(c))

        if not keep:
            raise RuntimeError(f"No valid HR-class labels found for range {self.hr_min}..{self.hr_max}.")

        self.ppg = x_ppg[keep]
        self.y = np.asarray(y_cls, dtype=np.int64)

    def __len__(self):
        return int(len(self.y))

    def __getitem__(self, i: int):
        ppg = _znorm_1d(self.ppg[i])
        x = torch.from_numpy(ppg).float().unsqueeze(0)   # (1,W)
        y = torch.tensor(int(self.y[i]), dtype=torch.long)
        return x, y


# -----------------------------
# Main loader (subject_val only)
# -----------------------------
def prep_wild(args):
    """
    Uses:
      args.cases == 'subject_val'
      args.target_domain: fold id '0'..'4' (same as old)
      args.split_ratio: window-level val split ratio inside source subjects
      args.batch_size, args.num_workers
      args.hr_min/args.hr_max or wild_hr_min/wild_hr_max (either is fine)

    Returns:
      [source_loader], val_loader, target_loader
    """
    n_subjects = len(SUBJ_FILES)
    if n_subjects == 0:
        raise FileNotFoundError(f"No {DEFAULT_PATTERN} files found in {NPZ_DIR}")

    if getattr(args, "cases", "") != "subject_val":
        raise ValueError("prep_wild supports args.cases == 'subject_val' only for this PPG-only HR setup.")

    hr_min = int(getattr(args, "hr_min", getattr(args, "wild_hr_min", DEFAULT_HR_MIN)))
    hr_max = int(getattr(args, "hr_max", getattr(args, "wild_hr_max", DEFAULT_HR_MAX)))
    if hr_max < hr_min:
        raise ValueError(f"hr_max ({hr_max}) must be >= hr_min ({hr_min}).")

    expected_n_class = hr_max - hr_min + 1
    n_class_arg = getattr(args, "n_class", None)
    n_class = expected_n_class if n_class_arg is None else int(n_class_arg)
    if n_class != expected_n_class:
        print(f"[warn][wildppg] args.n_class={n_class} but hr range implies {expected_n_class} classes "
              f"(hr_min={hr_min}, hr_max={hr_max}).")

    target_list = _resolve_target_list(getattr(args, "target_domain", "0"), n_subjects)
    source_list = [i for i in range(n_subjects) if i not in target_list]

    # --- source: concat then window-level train/val split (same spirit as your old code)
    x_src, y_src = _concat_subjects(source_list)
    tr_idx, va_idx = _split_indices(len(y_src), split_ratio=float(getattr(args, "split_ratio", 0.2)), seed=123)

    train_ds = WildPPGHRDataset(x_src[tr_idx], y_src[tr_idx], hr_min=hr_min, hr_max=hr_max)
    val_ds   = WildPPGHRDataset(x_src[va_idx], y_src[va_idx], hr_min=hr_min, hr_max=hr_max)

    # --- target: held-out subjects
    x_tgt, y_tgt = _concat_subjects(target_list)
    test_ds = WildPPGHRDataset(x_tgt, y_tgt, hr_min=hr_min, hr_max=hr_max)

    batch_size = int(getattr(args, "batch_size", 64))
    num_workers = int(getattr(args, "num_workers", 0))

    source_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
    )
    target_loader = DataLoader(
        test_ds,
        batch_size=512,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
    )

    return [source_loader], val_loader, target_loader
