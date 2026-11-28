import numpy as np
from torch.utils.data import Dataset
import torch

class base_loader(Dataset):
    def __init__(self, samples, labels, args):
        self.samples = samples
        self.labels = labels
        self.args = args

    def __getitem__(self, index):
        sample, target, args = self.samples[index], self.labels[index], self.args[index]
        return sample, target

    def __len__(self):
        return len(self.samples)

class base_loader_token(Dataset):
    def __init__(self, samples, labels, specs, FT, args):
        self.samples = samples
        self.labels = labels
        self.specs = specs
        self.FT = FT
        self.args = args

    def __getitem__(self, index):
        sample, target, specs, FT = self.samples[index], self.labels[index], self.specs[index], self.FT[index]
        return sample, target, specs

    def __len__(self):
        return len(self.samples)

class base_loader_isoalign(Dataset):
    def __init__(self, samples, labels, specs, FT, args):
        self.samples = samples
        self.labels = labels
        self.specs = specs
        self.FT = FT
        self.args = args

    def __getitem__(self, index):
        sample, target, specs, FT = self.samples[index], self.labels[index], self.specs[index], self.FT[index]
        return sample, target, specs

    def __len__(self):
        return len(self.samples)

class WaveletPartsDataset(Dataset):
    """
    parts: list length 4 (or J), each np/torch array shaped (L_j, B)
    y:     labels or None
    to_mag: if complex input, take magnitude |.| to get real band signals
    """
    def __init__(self, parts, y=None, to_mag=False, dtype=torch.float32):
        # store as (B, L_j)
        self.levels = []
        for p in parts:
            t = torch.as_tensor(p)              # (L_j, B) possibly complex
            if to_mag and t.is_complex():
                t = t.abs()
            # move sample dim first: (B, L_j)
            self.levels.append(t.transpose(0, 1).to(dtype))
        self.B = self.levels[0].shape[0]
        self.J = len(self.levels)
        self.y = None if y is None else torch.as_tensor(y)

    def __len__(self):
        return self.B

    def __getitem__(self, idx):
        # return list of J tensors, each (L_j,) for this sample
        x = [lev[idx] for lev in self.levels]
        return (x, self.y[idx]) if self.y is not None else x

def collate_wavelet(batch):
    """
    batch: list of N items; each item is either [x_j...] or ([x_j...], y)
    returns:
      level_batches: list length J; each is (N, 1, L_j) ready for Conv1d
      y (optional):  (N,)
    """
    with_labels = isinstance(batch[0], tuple)
    if with_labels:
        xs_list, ys = zip(*batch)        # xs_list: length N; each list len J
    else:
        xs_list = batch
        ys = None

    J = len(xs_list[0])
    level_batches = []
    for j in range(J):
        # stack sequences for level j (variable L_j, but same across samples)
        Xj = torch.stack([x[j] for x in xs_list], dim=0)  # (N, L_j)
        Xj = Xj.unsqueeze(1).contiguous()                 # (N, 1, L_j) for Conv1d
        level_batches.append(Xj)

    if with_labels:
        ys = torch.stack([torch.as_tensor(y) for y in ys])
        return level_batches, ys
    return level_batches


# --------- Dataset for a dict of batched tensors ---------
class TuplesDataset(Dataset):
    """
    tuples_dict: dict with tensors shaped (B, C, N) or (B, N)
                 required keys: 'f1_hz', 'f2_hz', 'dt', 'ratio'
    y          : tensor/list/array of shape (B,) or None
    """
    def __init__(self, tuples_dict, y=None):
        required = ("f1_hz", "f2_hz", "dt", "ratio")
        for k in required:
            if k not in tuples_dict:
                raise KeyError(f"tuples_dict missing key '{k}'")

        # convert to tensors and check batch size B
        data = {k: torch.as_tensor(v) for k, v in tuples_dict.items()}
        Bs = {v.shape[0] for v in data.values()}
        if len(Bs) != 1:
            raise ValueError(f"All tensors must agree on batch dim 0, got sizes {Bs}")
        self.B = Bs.pop()

        # standardize dtypes
        self.data = {
            "f1_hz": data["f1_hz"].float(),   # (B, C, N) or (B, N)
            "f2_hz": data["f2_hz"].float(),
            "dt":    data["dt"].long(),
            "ratio": data["ratio"].float(),
        }
        # optional precomputed mask in tuples_dict (will be sliced too)
        if "mask" in data:
            self.data["mask"] = data["mask"].bool()

        # labels
        self.y = None if y is None else torch.as_tensor(y).long()
        if self.y is not None and self.y.numel() != self.B:
            raise ValueError(f"y has length {self.y.numel()} but B={self.B}")

    def __len__(self):
        return self.B

    def __getitem__(self, idx):
        sample = {k: v[idx] for k, v in self.data.items()}  # shapes now (C,N) or (N)
        if self.y is None:
            return sample
        return sample, self.y[idx]

# --------- Collate: stack, flatten channels, build mask ---------
def collate_tuples_from_tensor_dict(batch, flatten_channels=True, device="cpu"):
    """
    batch: list of samples from TuplesTensorDictDataset
           each sample is dict or (dict, y)
    Returns:
      (X, y) where X has:
        f1_hz, f2_hz, ratio: (B, L) float
        dt:                  (B, L) long
        mask:                (B, L) bool (True=PAD; here all False unless provided)
    """
    with_labels = isinstance(batch[0], tuple)
    if with_labels:
        samples, ys = zip(*batch)
        y = torch.stack([torch.as_tensor(v).long() for v in ys]).to(device)
    else:
        samples = batch
        y = None

    # helper to flatten (C,N) -> (L,) if requested
    def _flat(x):
        x = torch.as_tensor(x)
        if flatten_channels and x.ndim == 2:
            return x.reshape(-1)
        return x.reshape(-1) if x.ndim > 1 else x  # ensure 1D

    f1_list, f2_list, dt_list, r_list, mask_list = [], [], [], [], []
    for s in samples:
        f1_list.append(_flat(s["f1_hz"]).float())
        f2_list.append(_flat(s["f2_hz"]).float())
        dt_list.append(_flat(s["dt"]).long())
        r_list .append(_flat(s["ratio"]).float())
        if "mask" in s:
            mask_list.append(_flat(s["mask"]).bool())
        else:
            mask_list.append(None)

    # assume equal length across samples (since your dict is batched/padded already)
    Ls = [t.numel() for t in f1_list]
    if len(set(Ls)) != 1:
        raise ValueError(f"Sequences have different lengths: {Ls}. "
                         f"If you need padding, say the word and I’ll switch this collate to pad.")
    L = Ls[0]
    B = len(samples)

    f1 = torch.stack(f1_list).to(device)  # (B, L)
    f2 = torch.stack(f2_list).to(device)
    dt = torch.stack(dt_list).to(device)
    ra = torch.stack(r_list ).to(device)

    if mask_list[0] is not None:
        mask = torch.stack([m if m is not None else torch.zeros(L, dtype=torch.bool)
                            for m in mask_list]).to(device)
    else:
        mask = torch.zeros(B, L, dtype=torch.bool, device=device)  # no PAD by default

    X = {"f1_hz": f1, "f2_hz": f2, "dt": dt, "ratio": ra, "mask": mask}
    return (X, y) if with_labels else (X, None)
