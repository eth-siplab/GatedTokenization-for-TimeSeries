# data_preprocess/data_preprocess_cinc2017.py
import os
import glob
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_CINC_NPZ_DIR = os.environ.get("CINC2017_NPZ_DIR", "data/cinc2017/npz30s")
DEFAULT_PATTERN = "*.npz"

# -------------------------
# IO helpers
# -------------------------
def _list_files(npz_dir: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(npz_dir, DEFAULT_PATTERN)))
    if not files:
        raise FileNotFoundError(f"No CINC2017 NPZ files found under {npz_dir!r} with pattern {DEFAULT_PATTERN!r}")
    return files

def _record_id_from_npz(path: str) -> str:
    """
    Extract record id so that ALL windows from the same record stay together.
    Expected filename examples:
      A00001.npz
      A00001_000.npz
      A00001_window12.npz
    Rule: take basename, split at first '_' if present, else strip extension.
    """
    b = os.path.basename(path)
    stem = os.path.splitext(b)[0]
    rid = stem.split("_", 1)[0]
    return rid

@lru_cache(maxsize=None)
def _load_npz(path: str) -> Tuple[np.ndarray, int]:
    z = np.load(path, allow_pickle=True)
    return z["x"], int(z["y"])

# -------------------------
# Dataset (loads on the fly)
# -------------------------
class CINC2017NPZDataset(Dataset):
    """
    Returns:
      x: torch.float32 (1, T)
      y: torch.long scalar in {0..K-1}
    """
    def __init__(self, files: List[str]):
        self.files = list(files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        x, y = _load_npz(self.files[idx])
        x = torch.as_tensor(x, dtype=torch.float32)  # (1,T)
        y = torch.tensor(y, dtype=torch.long)
        return x, y

# -------------------------
# Grouped, stratified split (by record)
# -------------------------
def _build_record_index(files: List[str]) -> Tuple[List[str], np.ndarray, Dict[str, List[str]]]:
    """
    Groups windows by record id and assigns one label per record.
    Returns:
      records: list of record ids
      y_rec: (n_records,) label per record
      rec2files: mapping record->list(npz windows)
    """
    rec2files: Dict[str, List[str]] = {}
    for p in files:
        rid = _record_id_from_npz(p)
        rec2files.setdefault(rid, []).append(p)

    records = sorted(rec2files.keys())

    y_rec = []
    for rid in records:
        # infer record label from its windows; ensure consistent
        ys = []
        for p in rec2files[rid]:
            _, y = _load_npz(p)
            ys.append(int(y))
        # use first label; if inconsistent, majority vote (and you can inspect later)
        ys_arr = np.asarray(ys, dtype=np.int64)
        if not np.all(ys_arr == ys_arr[0]):
            # majority vote fallback
            vals, cnts = np.unique(ys_arr, return_counts=True)
            y0 = int(vals[np.argmax(cnts)])
        else:
            y0 = int(ys_arr[0])
        y_rec.append(y0)

    return records, np.asarray(y_rec, dtype=np.int64), rec2files

def _stratified_split_records(
    records: List[str],
    y_rec: np.ndarray,
    test_ratio: float,
    val_ratio: float,
    seed: int
) -> Tuple[List[str], List[str], List[str]]:
    """
    Stratified by class *at record level*.
    val_ratio is computed on the remaining (non-test) records.
    """
    rng = np.random.default_rng(seed)
    records = np.asarray(records)
    y_rec = np.asarray(y_rec, dtype=np.int64)

    train_recs, val_recs, test_recs = [], [], []
    classes = np.unique(y_rec)

    for c in classes:
        idx_c = np.where(y_rec == c)[0]
        rng.shuffle(idx_c)

        n_c = len(idx_c)
        n_test = max(1, int(round(test_ratio * n_c))) if n_c > 1 else 0
        test_idx = idx_c[:n_test]
        rest_idx = idx_c[n_test:]

        n_val = max(1, int(round(val_ratio * len(rest_idx)))) if len(rest_idx) > 1 else 0
        val_idx = rest_idx[:n_val]
        train_idx = rest_idx[n_val:]

        # avoid empty train for tiny classes
        if len(train_idx) == 0 and len(val_idx) > 0:
            train_idx, val_idx = val_idx, train_idx

        test_recs.append(records[test_idx])
        val_recs.append(records[val_idx])
        train_recs.append(records[train_idx])

    train_recs = np.concatenate(train_recs).tolist() if train_recs else []
    val_recs   = np.concatenate(val_recs).tolist() if val_recs else []
    test_recs  = np.concatenate(test_recs).tolist() if test_recs else []

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    rng.shuffle(test_recs)
    return train_recs, val_recs, test_recs

def _expand_records_to_files(recs: List[str], rec2files: Dict[str, List[str]]) -> List[str]:
    out = []
    for r in recs:
        out.extend(rec2files[r])
    return sorted(out)

# -------------------------
# Public entry point
# -------------------------
def prep_cinc2017(args):
    """
    Principled, leak-free split:
      - group by record id (A00001, ...)
      - stratify by record label
      - assign all windows of a record to exactly one split
    Returns:
      train_ds, val_ds, test_ds   (datasets, NOT loaders)
    """
    if getattr(args, "cases", "") != "subject_val":
        raise ValueError(f"Unknown args.cases={getattr(args,'cases',None)!r} for cinc2017 (expected 'subject_val').")

    npz_dir = getattr(args, "cinc2017_npz_dir", DEFAULT_CINC_NPZ_DIR)
    files = _list_files(npz_dir)

    seed = int(getattr(args, "seed", 1234))
    test_ratio = float(getattr(args, "cinc2017_test_ratio", getattr(args, "test_ratio", 0.10)))
    val_ratio = float(getattr(args, "cinc2017_val_fraction_of_remaining", getattr(args, "split_ratio", 0.10)))

    records, y_rec, rec2files = _build_record_index(files)
    train_recs, val_recs, test_recs = _stratified_split_records(
        records=records, y_rec=y_rec,
        test_ratio=test_ratio, val_ratio=val_ratio,
        seed=seed
    )

    train_files = _expand_records_to_files(train_recs, rec2files)
    val_files   = _expand_records_to_files(val_recs, rec2files)
    test_files  = _expand_records_to_files(test_recs, rec2files)

    train_ds = CINC2017NPZDataset(train_files)
    val_ds   = CINC2017NPZDataset(val_files)
    test_ds  = CINC2017NPZDataset(test_files)

    return train_ds, val_ds, test_ds
