import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DEFAULT_PACKED_DIR = os.environ.get(
    "SLEEPEDFX_PACKED_DIR",
    "data/sleep-edfx/packed_sleepedf_fpzcz_100hz_30s",
)

class SleepEDFMMap(Dataset):
    """
    Reads from split_x.npy / split_y.npy (memmapped).
    Returns:
      x: (1, 3000) float32
      y: long scalar in {0..4}
    """
    def __init__(self, x_path: str, y_path: str):
        self.X = np.load(x_path, mmap_mode="r")  # (N,3000) float32
        self.Y = np.load(y_path, mmap_mode="r")  # (N,) int64
        if self.X.ndim != 2 or self.Y.ndim != 1 or self.X.shape[0] != self.Y.shape[0]:
            raise RuntimeError(f"Bad shapes: X={self.X.shape}, Y={self.Y.shape}")

    def __len__(self):
        return int(self.Y.shape[0])

    def __getitem__(self, i):
        # copy makes it writable and also contiguous
        x_np = np.array(self.X[i], copy=True)          # (3000,)
        x = torch.from_numpy(x_np).unsqueeze(0)        # (1,3000) float32 already
        y = torch.tensor(int(self.Y[i]), dtype=torch.long)
        return x, y


def prep_sleepedf(args):
    packed_dir = getattr(args, "sleepedf_packed_dir", DEFAULT_PACKED_DIR)
    meta_path = os.path.join(packed_dir, "packed_meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    def read_split(name):
        paths = []
        for key in ("x_path", "y_path"):
            path = meta[name][key]
            if not os.path.isfile(path):
                path = os.path.join(packed_dir, os.path.basename(path))
            paths.append(path)
        return SleepEDFMMap(*paths)

    return read_split("train"), read_split("val"), read_split("test")
