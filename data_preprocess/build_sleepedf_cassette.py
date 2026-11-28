import argparse
import csv
import os
import random
from collections import Counter

import numpy as np
from pyedflib import EdfReader


DEFAULT_ROOT = "data/sleep-edfx"
DEFAULT_PSG_DIR = os.path.join(DEFAULT_ROOT, "sleep-cassette")
DEFAULT_NPZ_DIR = os.path.join(DEFAULT_ROOT, "npz_fpzcz_100hz_30s")
DEFAULT_MANIFEST = os.path.join(DEFAULT_ROOT, "manifest_epochs_npz.csv")

TARGET_CHANNEL = "EEG Fpz-Cz"
TARGET_FS = 100
EPOCH_SECONDS = 30
EPOCH_SAMPLES = TARGET_FS * EPOCH_SECONDS
KEEP_LABELS = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}


def _participant_id(subject_id: str) -> str:
    return str(subject_id)[:-1]


def _split_counts(n_subjects: int) -> tuple[int, int, int]:
    n_train = int(round(0.6 * n_subjects))
    n_val = int(round(0.2 * n_subjects))
    n_test = n_subjects - n_train - n_val
    return n_train, n_val, n_test


def _subject_split_map(subject_ids: list[str], seed: int) -> dict[str, str]:
    participant_ids = sorted({_participant_id(subject_id) for subject_id in subject_ids})
    random.Random(seed).shuffle(participant_ids)
    n_train, n_val, n_test = _split_counts(len(participant_ids))
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    return dict(zip(participant_ids, splits))


def _find_hypnogram(psg_filename: str, psg_dir: str) -> str:
    prefix = psg_filename.replace("-PSG.edf", "")[:-1]
    matches = sorted(
        name for name in os.listdir(psg_dir)
        if name.startswith(prefix) and name.endswith("-Hypnogram.edf")
    )
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one hypnogram for {psg_filename}, found {matches}")
    return os.path.join(psg_dir, matches[0])


def _read_signal(psg_path: str) -> np.ndarray:
    reader = EdfReader(psg_path)
    try:
        labels = reader.getSignalLabels()
        if TARGET_CHANNEL not in labels:
            raise RuntimeError(f"{psg_path}: missing channel {TARGET_CHANNEL}; have {labels}")
        idx = labels.index(TARGET_CHANNEL)
        fs = float(reader.getSampleFrequency(idx))
        if int(round(fs)) != TARGET_FS:
            raise RuntimeError(f"{psg_path}: expected fs={TARGET_FS}, got {fs}")
        signal = reader.readSignal(idx).astype(np.float32, copy=False)
    finally:
        reader.close()
    return signal


def _read_epochs(signal: np.ndarray, hyp_path: str) -> tuple[np.ndarray, np.ndarray]:
    reader = EdfReader(hyp_path)
    try:
        onsets, durations, descriptions = reader.readAnnotations()
    finally:
        reader.close()

    x_epochs = []
    y_epochs = []
    for onset, duration, desc in zip(onsets, durations, descriptions):
        label = KEEP_LABELS.get(str(desc))
        if label is None:
            continue
        onset_s = int(round(float(onset)))
        duration_s = int(round(float(duration)))
        if duration_s % EPOCH_SECONDS != 0:
            raise RuntimeError(f"{hyp_path}: non-30s annotation {desc!r} at {onset_s}s for {duration_s}s")
        n_epochs = duration_s // EPOCH_SECONDS
        start = onset_s * TARGET_FS
        if n_epochs == 0 or start >= signal.shape[0]:
            continue
        available_epochs = (signal.shape[0] - start) // EPOCH_SAMPLES
        if available_epochs <= 0:
            continue
        n_epochs = min(n_epochs, available_epochs)
        stop = start + n_epochs * EPOCH_SAMPLES
        segment = signal[start:stop]
        epochs = segment.reshape(n_epochs, EPOCH_SAMPLES)
        x_epochs.append(epochs)
        y_epochs.append(np.full(n_epochs, label, dtype=np.int64))

    if not x_epochs:
        raise RuntimeError(f"{hyp_path}: no valid epochs extracted")
    x = np.concatenate(x_epochs, axis=0).astype(np.float32, copy=False)
    y = np.concatenate(y_epochs, axis=0).astype(np.int64, copy=False)
    return x, y


def _record_id_from_psg(psg_filename: str) -> str:
    return psg_filename.replace("-PSG.edf", "")


def _subject_id_from_record(record_id: str) -> str:
    return record_id[:6]


def build_all(psg_dir: str, npz_dir: str, manifest_path: str, seed: int, overwrite_npz: bool):
    os.makedirs(npz_dir, exist_ok=True)
    psg_files = sorted(name for name in os.listdir(psg_dir) if name.startswith("SC") and name.endswith("-PSG.edf"))
    if not psg_files:
        raise RuntimeError(f"no cassette PSGs found in {psg_dir}")

    record_rows = []
    for psg_name in psg_files:
        record_id = _record_id_from_psg(psg_name)
        subject_id = _subject_id_from_record(record_id)
        psg_path = os.path.join(psg_dir, psg_name)
        hyp_path = _find_hypnogram(psg_name, psg_dir)
        npz_path = os.path.join(npz_dir, f"{record_id}.npz")

        if overwrite_npz or not os.path.exists(npz_path):
            signal = _read_signal(psg_path)
            x, y = _read_epochs(signal, hyp_path)
            np.savez_compressed(
                npz_path,
                x=x,
                y=y,
                fs=np.int64(TARGET_FS),
                channel=np.array(TARGET_CHANNEL),
                record_id=np.array(record_id),
                subject_id=np.array(subject_id),
            )
        else:
            with np.load(npz_path, allow_pickle=False) as z:
                x = z["x"]
                y = z["y"]
                if x.ndim != 2 or x.shape[1] != EPOCH_SAMPLES or y.ndim != 1 or x.shape[0] != y.shape[0]:
                    raise RuntimeError(f"{npz_path}: invalid existing npz shapes x={x.shape} y={y.shape}")

        record_rows.append(
            {
                "npz_path": npz_path,
                "record_id": record_id,
                "subject_id": subject_id,
                "participant_id": _participant_id(subject_id),
                "n_epochs": int(x.shape[0]),
            }
        )

    split_map = _subject_split_map([row["subject_id"] for row in record_rows], seed=seed)
    for row in record_rows:
        row["split"] = split_map[row["participant_id"]]

    fieldnames = ["npz_path", "record_id", "subject_id", "participant_id", "n_epochs", "split"]
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(record_rows)

    subject_counts = Counter(split_map.values())
    record_counts = Counter(row["split"] for row in record_rows)
    print(f"wrote manifest: {manifest_path}")
    print(f"participants: {dict(subject_counts)}")
    print(f"records: {dict(record_counts)}")
    print(f"npz records: {len(record_rows)}")


def main():
    parser = argparse.ArgumentParser(description="Build full Sleep-EDFx cassette NPZ cache and subject-level manifest.")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--psg-dir")
    parser.add_argument("--npz-dir")
    parser.add_argument("--manifest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite-npz", action="store_true")
    parser.add_argument("--backup-manifest", default="")
    args = parser.parse_args()
    args.psg_dir = args.psg_dir or os.path.join(args.root, "sleep-cassette")
    args.npz_dir = args.npz_dir or os.path.join(args.root, "npz_fpzcz_100hz_30s")
    args.manifest = args.manifest or os.path.join(args.root, "manifest_epochs_npz.csv")

    if args.backup_manifest and os.path.exists(args.manifest):
        with open(args.manifest, "r", newline="") as src, open(args.backup_manifest, "w", newline="") as dst:
            dst.write(src.read())

    build_all(
        psg_dir=args.psg_dir,
        npz_dir=args.npz_dir,
        manifest_path=args.manifest,
        seed=args.seed,
        overwrite_npz=bool(args.overwrite_npz),
    )


if __name__ == "__main__":
    main()
