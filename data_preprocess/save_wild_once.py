import argparse
import os
import glob
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly


def _butter_bandpass_sos(low_hz: float, high_hz: float, fs: float, order: int = 4):
    nyq = 0.5 * fs
    low = low_hz / nyq
    high = high_hz / nyq
    return butter(order, [low, high], btype="bandpass", output="sos")


def _filter_downsample_ppg_windows(ppg_128: np.ndarray,
                                  sos,
                                  up: int = 25,
                                  down: int = 128,
                                  out_len: int = 200) -> np.ndarray:
    """
    ppg_128: (nW, 1024) or (nW, L) at 128Hz for 8s
    returns: (nW, 200) float32
    """
    ppg_128 = np.asarray(ppg_128)
    if ppg_128.ndim != 2:
        raise ValueError(f"Expected ppg 2D (nW, L), got shape {ppg_128.shape}")

    nW = ppg_128.shape[0]
    out = np.empty((nW, out_len), dtype=np.float32)

    for i in range(nW):
        x = np.asarray(ppg_128[i], dtype=np.float32).reshape(-1)

        # handle bad windows
        if x.size == 0 or (not np.isfinite(x).all()) or float(np.std(x)) == 0.0:
            out[i] = 0.0
            continue

        # 4th order bandpass 0.5-4 Hz, zero-phase
        xf = sosfiltfilt(sos, x)

        # resample 128 -> 25 (non-integer factor)
        y = resample_poly(xf, up=up, down=down).astype(np.float32)

        # enforce exact length 200 (8s*25Hz)
        if y.size != out_len:
            if y.size > out_len:
                y = y[:out_len]
            else:
                y = np.pad(y, (0, out_len - y.size))

        out[i] = y

    return out


def convert_wild_to_ppg25(in_dir: str,
                          out_dir: str,
                          pattern: str = "seg_*.npz",
                          overwrite: bool = False,
                          save_float16: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    in_files = sorted(glob.glob(os.path.join(in_dir, pattern)))
    if not in_files:
        raise FileNotFoundError(f"No input files found in {in_dir!r} with pattern {pattern!r}")

    sos = _butter_bandpass_sos(0.5, 4.0, fs=128.0, order=4)

    for in_path in in_files:
        base = os.path.basename(in_path)
        stem = os.path.splitext(base)[0]
        out_path = os.path.join(out_dir, f"{stem}_ppg25.npz")

        if (not overwrite) and os.path.exists(out_path):
            print(f"[skip] {out_path}")
            continue

        z = np.load(in_path, allow_pickle=True)
        if "ppg" not in z or "ibi_ecg_ms" not in z:
            print(f"[skip] missing keys in {in_path} (need ppg, ibi_ecg_ms)")
            continue

        ppg_128 = z["ppg"]          # (nW, 1024) float16 typically
        ibi = z["ibi_ecg_ms"]       # (nW,) object ragged

        ppg_25 = _filter_downsample_ppg_windows(ppg_128, sos=sos, up=25, down=128, out_len=200)

        if save_float16:
            ppg_25 = ppg_25.astype(np.float16)

        # keep ibi as object array (ragged)
        ibi = np.asarray(ibi, dtype=object)

        np.savez_compressed(out_path, ppg=ppg_25, ibi_ecg_ms=ibi)
        print(f"[ok] {in_path} -> {out_path}  ppg:{ppg_25.shape} ibi:{ibi.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert windowed 128 Hz PPG to 25 Hz")
    parser.add_argument("in_dir")
    parser.add_argument("out_dir")
    args = parser.parse_args()
    convert_wild_to_ppg25(args.in_dir, args.out_dir)
