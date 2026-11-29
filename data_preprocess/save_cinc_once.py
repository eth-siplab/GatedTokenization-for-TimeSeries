import os
import glob
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

# ----------------------------
# Settings
# ----------------------------
IN_DIR = os.environ.get("CINC2017_RAW_DIR", "data/cinc2017/training2017")
REF_CSV = os.path.join(IN_DIR, "REFERENCE.csv")
OUT_DIR = os.environ.get("CINC2017_NPZ_DIR", "data/cinc2017/npz30s")

FS = 300.0
LOW, HIGH = 0.5, 40.0
ORDER = 4

# fixed length
SECS = 30
OUT_LEN = int(SECS * FS)  # 9000

LABELS = {"N": 0, "A": 1, "O": 2, "~": 3}

# ----------------------------
def _bandpass_sos(fs: float, low: float, high: float, order: int = 4):
    nyq = 0.5 * fs
    return butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")

_SOS = _bandpass_sos(FS, LOW, HIGH, ORDER)

def _load_ecg_mat(mat_path: str) -> np.ndarray:
    """
    Challenge 2017 .mat usually stores ECG in variable named 'val' shape (1, N).
    """
    m = loadmat(mat_path)
    if "val" not in m:
        raise KeyError(f"'val' not found in {mat_path}")
    x = np.asarray(m["val"]).squeeze()
    return x.astype(np.float32)

def _fix_len_center(x: np.ndarray, out_len: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = x.size
    if n == out_len:
        return x
    if n > out_len:
        s = (n - out_len) // 2
        return x[s:s + out_len]
    # pad
    pad = out_len - n
    left = pad // 2
    right = pad - left
    return np.pad(x, (left, right), mode="constant")

def _preprocess(x: np.ndarray) -> np.ndarray:
    # safety
    if x.size == 0 or (not np.isfinite(x).all()) or float(np.std(x)) == 0.0:
        return np.zeros((OUT_LEN,), dtype=np.float32)
    # bandpass zero-phase
    xf = sosfiltfilt(_SOS, x)
    # fixed length
    xf = _fix_len_center(xf, OUT_LEN)
    # z-norm per record
    m = float(np.mean(xf))
    s = float(np.std(xf))
    if (not np.isfinite(s)) or s < 1e-6:
        s = 1.0
    return ((xf - m) / s).astype(np.float32)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    ref = pd.read_csv(REF_CSV, header=None, names=["rec", "label"])
    ref = ref[ref["label"].isin(LABELS.keys())].reset_index(drop=True)

    n_ok = 0
    for i, row in ref.iterrows():
        rec = row["rec"]
        lab = row["label"]
        y = LABELS[lab]

        mat_path = os.path.join(IN_DIR, f"{rec}.mat")
        out_path = os.path.join(OUT_DIR, f"{rec}.npz")

        if os.path.exists(out_path):
            continue

        try:
            x = _load_ecg_mat(mat_path)
            x = _preprocess(x)
        except Exception as e:
            print(f"[skip] {rec}: {e}")
            continue

        # save
        # x: (1, T) float16 to save space; y: uint8
        np.savez_compressed(
            out_path,
            x=x.astype(np.float16)[None, :],
            y=np.uint8(y),
            rec=str(rec),
        )
        n_ok += 1
        if (i + 1) % 500 == 0:
            print(f"{i+1}/{len(ref)} processed")

    print(f"[done] wrote {n_ok} NPZ files to {OUT_DIR}")

if __name__ == "__main__":
    main()
