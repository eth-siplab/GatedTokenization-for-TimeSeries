import os
import glob
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

DEFAULT_BIDMC_DIR = os.environ.get("BIDMC_NPZ_DIR_PPG25", "data/bidmc/ppg25")
DEFAULT_PATTERN = "seg_*_ppg25.npz"

# 180 labels: 30..209 inclusive
DEFAULT_HR_MIN = 30
DEFAULT_HR_MAX = 209


# ----------------------------
# Helpers
# ----------------------------
def _znorm_1d(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x.astype(np.float32)
    m = float(np.mean(x))
    s = float(np.std(x))
    if not np.isfinite(s) or s <= eps:
        s = 1.0
    return ((x - m) / s).astype(np.float32)


def _clean_ibi_entry(x) -> Optional[np.ndarray]:
    if x is None:
        return None
    a = np.asarray(x, dtype=np.float32).ravel()
    a = a[np.isfinite(a)]
    return a if a.size else None


def _mean_ibi_ms(ibi_ecg_ms_entry) -> float:
    ibi = _clean_ibi_entry(ibi_ecg_ms_entry)
    if ibi is None:
        return float("nan")
    return float(np.nanmean(ibi))


def _bpm_from_ibi_ms(ibi_ms: float) -> float:
    if not np.isfinite(ibi_ms) or ibi_ms <= 0:
        return float("nan")
    return float(60000.0 / ibi_ms)


def _bpm_to_class(bpm: float, hr_min: int, hr_max: int) -> Optional[int]:
    if not np.isfinite(bpm):
        return None
    bpm_i = int(np.rint(bpm))
    if bpm_i < hr_min or bpm_i > hr_max:
        return None
    return int(bpm_i - hr_min)


def _subject_files(npz_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(npz_dir, DEFAULT_PATTERN)))
    if not files:
        raise FileNotFoundError(f"No BIDMC NPZ files found under {npz_dir!r} with pattern {DEFAULT_PATTERN!r}")
    return files


@lru_cache(maxsize=None)
def _load_subject(file_path: str) -> Dict[str, np.ndarray]:
    z = np.load(file_path, allow_pickle=True)
    return {"ppg": z["ppg"], "ibi_ecg_ms": z["ibi_ecg_ms"]}


# ----------------------------
# Dataset: PPG(25Hz) -> HR class
# ----------------------------
class _BIDMCPPGLabeledDataset(Dataset):
    """
    Returns:
      x: torch.float32, shape (1, 200)  (z-normed PPG)
      y: torch.int64, scalar class in [0, 179]
    """
    def __init__(self, files: List[str], subject_ids: List[int], hr_min: int, hr_max: int):
        self.files = files
        self.subject_ids = list(map(int, subject_ids))
        self.hr_min = int(hr_min)
        self.hr_max = int(hr_max)

        self._index: List[Tuple[int, int, int]] = []  # (sid, widx, y_cls)
        for sid in self.subject_ids:
            d = _load_subject(self.files[sid])
            n = len(d["ppg"])
            for widx in range(n):
                ibi_ms = _mean_ibi_ms(d["ibi_ecg_ms"][widx])
                bpm = _bpm_from_ibi_ms(ibi_ms)
                y_cls = _bpm_to_class(bpm, self.hr_min, self.hr_max)
                if y_cls is not None:
                    self._index.append((sid, widx, int(y_cls)))

        if not self._index:
            raise RuntimeError(f"No valid HR-class labels found for range {self.hr_min}..{self.hr_max}.")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        sid, widx, y_cls = self._index[idx]
        d = _load_subject(self.files[sid])

        ppg_win = _znorm_1d(d["ppg"][widx])  # already 25Hz, length ~200
        x = torch.from_numpy(ppg_win).float().unsqueeze(0)  # (1, 200)
        y = torch.tensor(y_cls, dtype=torch.long)
        return x, y


# ----------------------------
# 10-fold by subject + subject-level val split
# ----------------------------
def _split_kfold_subjects(n_subjects: int, fold_idx: int, k: int = 10, seed: int = 1234):
    k = max(2, min(int(k), n_subjects))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_subjects)
    folds = np.array_split(perm, k)

    kk = int(fold_idx) % k
    test_s = np.asarray(folds[kk], dtype=int)
    trainval_s = np.asarray([s for i, f in enumerate(folds) if i != kk for s in f], dtype=int)
    return trainval_s, test_s


def _split_val_from_train_subjects(trainval_subjects: np.ndarray, val_ratio: float, seed: int = 1234):
    rng = np.random.RandomState(seed + 1)
    tv = rng.permutation(trainval_subjects)
    n = len(tv)
    n_val = max(1, int(round(val_ratio * n)))
    val_s = np.sort(tv[:n_val])
    train_s = np.sort(tv[n_val:])
    if train_s.size == 0:
        train_s, val_s = val_s, train_s
    return train_s, val_s


def prep_bidmc(args):
    """
    args.cases must be 'subject_val' (your usage).
    Uses args.target_domain as fold index (0..9) for 10-fold subject CV.

    Returns: [source_loader], val_loader, target_loader
    """
    npz_dir = getattr(args, "bidmc_dir", DEFAULT_BIDMC_DIR)
    files = _subject_files(npz_dir)
    n_subjects = len(files)

    cases = getattr(args, "cases", "")
    if cases != "subject_val":
        raise ValueError("prep_bidmc supports args.cases == 'subject_val' only.")

    hr_min = int(getattr(args, "bidmc_hr_min", DEFAULT_HR_MIN))
    hr_max = int(getattr(args, "bidmc_hr_max", DEFAULT_HR_MAX))
    if hr_max < hr_min:
        raise ValueError(f"bidmc_hr_max ({hr_max}) must be >= bidmc_hr_min ({hr_min}).")

    expected_n_class = hr_max - hr_min + 1  # 180 by default
    n_class = int(getattr(args, "n_class", expected_n_class))
    if n_class != expected_n_class:
        print(f"[warn][bidmc] args.n_class={n_class} but hr range implies {expected_n_class} classes "
              f"(hr_min={hr_min}, hr_max={hr_max}).")

    batch_size = int(getattr(args, "batch_size", 64))
    num_workers = int(getattr(args, "num_workers", 4))
    val_ratio = float(getattr(args, "split_ratio", 0.10))

    fold_idx = int(getattr(args, "target_domain", 0))
    trainval_s, test_s = _split_kfold_subjects(n_subjects, fold_idx, k=10, seed=1234)
    train_s, val_s = _split_val_from_train_subjects(trainval_s, val_ratio=val_ratio, seed=1234)

    train_ds = _BIDMCPPGLabeledDataset(files, train_s.tolist(), hr_min=hr_min, hr_max=hr_max)
    val_ds   = _BIDMCPPGLabeledDataset(files, val_s.tolist(),   hr_min=hr_min, hr_max=hr_max)
    test_ds  = _BIDMCPPGLabeledDataset(files, test_s.tolist(),  hr_min=hr_min, hr_max=hr_max)

    source_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    target_loader = DataLoader(
        test_ds,
        batch_size=512,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return [source_loader], val_loader, target_loader
