import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DEFAULT_META = os.environ.get("CHAPMAN_META", "data/chapman/splits/chapman_4class_meta_strat_patient.csv")
DEFAULT_NPZ_DIR = os.environ.get("CHAPMAN_NPZ_DIR", "data/chapman/npz_4lead_100hz_10s")


def _pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Missing any of columns: {candidates}. Have: {df.columns.tolist()}")


def _to_npz_path(rp: str, npz_dir: str) -> str:
    rp = str(rp)

    # If record_path looks like ".../WFDBRecords/01/010/JS00001", keep only "WFDBRecords/01/010/JS00001"
    if "WFDBRecords/" in rp:
        rp = "WFDBRecords/" + rp.split("WFDBRecords/", 1)[1]

    # avoid absolute path artifacts (your conversion uses rp.replace("/", "_"))
    rp = rp.lstrip("/")

    return os.path.join(npz_dir, rp.replace("/", "_") + ".npz")


def _print_split_counts_once(split_name: str, df: pd.DataFrame, y_col: str):
    vc = df[y_col].value_counts().sort_index()
    total = int(vc.sum())
    parts = ", ".join([f"{int(k)}:{int(v)}" for k, v in vc.items()])
    print(f"[chapman] {split_name}: n={total} | class_counts {{{parts}}}")


class ChapmanNPZ(Dataset):
    """
    Loads (x,y) from precomputed NPZs.

    - Drops rows whose NPZ is missing (instead of crashing).
    - Drops rows whose NPZ contains non-finite values.
    - Prints how many were dropped (optional, you can disable).
    """
    def __init__(self, df, npz_dir=DEFAULT_NPZ_DIR, drop_missing=True, verbose=False):
        self.df = df.reset_index(drop=True).copy()
        self.npz_dir = npz_dir
        self.drop_missing = bool(drop_missing)

        self.rec_col = _pick_col(self.df, ["npz_path", "record_path", "record_id", "record"])
        self.y_col   = _pick_col(self.df, ["y_class", "y", "label", "target"])

        # enforce int labels
        self.df[self.y_col] = self.df[self.y_col].astype(int)

        # build paths
        if self.rec_col == "npz_path":
            paths = [
                path if os.path.isabs(path) or os.path.exists(path) else os.path.join(self.npz_dir, path)
                for path in self.df[self.rec_col].astype(str)
            ]
        else:
            paths = [_to_npz_path(rp, self.npz_dir) for rp in self.df[self.rec_col].astype(str).tolist()]

        keep = []
        missing_paths = []
        nonfinite_paths = []
        for p in paths:
            if not os.path.exists(p):
                keep.append(False)
                missing_paths.append(p)
                continue
            with np.load(p) as z:
                x = z["x"]
            is_finite = bool(np.isfinite(x).all())
            keep.append(is_finite)
            if not is_finite:
                nonfinite_paths.append(p)

        keep = np.array(keep, dtype=bool)
        self._dropped_missing = len(missing_paths)
        self._dropped_nonfinite = len(nonfinite_paths)
        self._dropped = self._dropped_missing + self._dropped_nonfinite

        if self._dropped and (not self.drop_missing):
            if missing_paths:
                raise FileNotFoundError(
                    f"Missing NPZ files: {self._dropped_missing}. Example:\n  {missing_paths[0]}"
                )
            raise ValueError(
                f"Found {self._dropped_nonfinite} Chapman NPZ files with non-finite values. "
                f"Example:\n  {nonfinite_paths[0]}"
            )

        if self._dropped and self.drop_missing:
            if verbose and missing_paths:
                print(
                    f"[chapman] dropping {self._dropped_missing} rows with missing NPZs. "
                    f"Example: {missing_paths[0]}"
                )
            if verbose and nonfinite_paths:
                print(
                    f"[chapman] dropping {self._dropped_nonfinite} rows with non-finite NPZ values. "
                    f"Example: {nonfinite_paths[0]}"
                )
            self.df = self.df.loc[keep].reset_index(drop=True)
            paths = [p for p, ok in zip(paths, keep.tolist()) if ok]

        self.paths = paths

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        z = np.load(self.paths[i])
        x = torch.from_numpy(z["x"]).float()  # (4, 1000)
        y = torch.tensor(int(self.df.loc[i, self.y_col]), dtype=torch.long)
        return x, y


def prep_chapman(args):
    """
    Returns train_ds, val_ds, test_ds.

    Also prints per-split class counts ONCE on main rank (or in non-DDP).
    """
    meta = getattr(args, "chapman_meta_4class", None) or DEFAULT_META
    npz_dir = getattr(args, "chapman_npz_dir", None) or DEFAULT_NPZ_DIR

    df = pd.read_csv(meta)

    # if your CSV has "y" but it's float like 4.26E+08 from Excel, you should fix earlier;
    # here we try to coerce safely
    y_col = _pick_col(df, ["y_class", "y", "label", "target"])
    df[y_col] = pd.to_numeric(df[y_col], errors="raise").astype(int)

    tr = df[df["split"] == "train"].copy()
    va = df[df["split"] == "val"].copy()
    te = df[df["split"] == "test"].copy()

    # main-rank detection (works both DDP + non-DDP)
    is_main = True
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            is_main = (dist.get_rank() == 0)
    except Exception:
        is_main = True

    # Print counts BEFORE dropping missing, so you know what split intended to be
    if is_main:
        _print_split_counts_once("train (csv)", tr, y_col)
        _print_split_counts_once("val   (csv)", va, y_col)
        _print_split_counts_once("test  (csv)", te, y_col)

    train_ds = ChapmanNPZ(tr, npz_dir=npz_dir, drop_missing=True, verbose=is_main)
    val_ds   = ChapmanNPZ(va, npz_dir=npz_dir, drop_missing=True, verbose=is_main)
    test_ds  = ChapmanNPZ(te, npz_dir=npz_dir, drop_missing=True, verbose=is_main)

    # Print counts AFTER dropping missing, so you know what you actually trained on
    if is_main:
        _print_split_counts_once("train (used)", train_ds.df, train_ds.y_col)
        _print_split_counts_once("val   (used)", val_ds.df,   val_ds.y_col)
        _print_split_counts_once("test  (used)", test_ds.df,  test_ds.y_col)
        dropped_missing_total = (
            train_ds._dropped_missing + val_ds._dropped_missing + test_ds._dropped_missing
        )
        dropped_nonfinite_total = (
            train_ds._dropped_nonfinite + val_ds._dropped_nonfinite + test_ds._dropped_nonfinite
        )
        dropped_total = train_ds._dropped + val_ds._dropped + test_ds._dropped
        if dropped_missing_total:
            print(f"[chapman] total dropped due to missing NPZ: {dropped_missing_total}")
        if dropped_nonfinite_total:
            print(f"[chapman] total dropped due to non-finite NPZ values: {dropped_nonfinite_total}")
        if dropped_total:
            print(f"[chapman] total dropped overall: {dropped_total}")

    return train_ds, val_ds, test_ds
