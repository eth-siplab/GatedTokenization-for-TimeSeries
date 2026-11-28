import os
import csv
import json
import numpy as np
from tqdm import tqdm

MANIFEST = os.environ.get(
    "SLEEPEDFX_EPOCH_MANIFEST",
    "data/sleep-edfx/manifest_epochs_npz.csv",
)

OUT_DIR = os.environ.get(
    "SLEEPEDFX_PACKED_DIR",
    "data/sleep-edfx/packed_sleepedf_fpzcz_100hz_30s",
)

# expected epoch length: 30s * 100Hz
EPOCH_LEN = 3000


def _infer_participant_id(rows):
    if not rows:
        return None
    if "participant_id" in rows[0]:
        return [str(row["participant_id"]) for row in rows]
    if "subject_id" in rows[0]:
        return [str(row["subject_id"])[:-1] for row in rows]
    return None


def _validate_manifest(rows):
    participant_ids = _infer_participant_id(rows)
    if participant_ids is None:
        return

    split_to_participants = {}
    for split in ["train", "val", "test"]:
        split_to_participants[split] = {
            participant_id
            for row, participant_id in zip(rows, participant_ids)
            if str(row["split"]) == split
        }

    for i, split_a in enumerate(["train", "val", "test"]):
        for split_b in ["train", "val", "test"][i + 1:]:
            overlap = split_to_participants[split_a] & split_to_participants[split_b]
            if overlap:
                overlap_str = ", ".join(sorted(overlap))
                raise RuntimeError(
                    f"participant leakage between {split_a} and {split_b}: {overlap_str}"
                )

def _count_epochs(rows) -> int:
    # If you have n_epochs column, use it (fast). Else read npz header.
    if rows and "n_epochs" in rows[0]:
        return int(sum(int(row["n_epochs"]) for row in rows))

    total = 0
    for row in rows:
        p = str(row["npz_path"])
        with np.load(p, allow_pickle=False) as z:
            total += int(z["x"].shape[0])
    return int(total)

def _pack_split(rows_split, split_name: str):
    os.makedirs(OUT_DIR, exist_ok=True)

    # total epochs
    n_total = _count_epochs(rows_split)
    if n_total <= 0:
        raise RuntimeError(f"{split_name}: no epochs found")

    x_path = os.path.join(OUT_DIR, f"{split_name}_x.npy")
    y_path = os.path.join(OUT_DIR, f"{split_name}_y.npy")

    # memmap targets
    X = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32, shape=(n_total, EPOCH_LEN))
    Y = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.int64,   shape=(n_total,))

    # record boundaries for debugging/analysis
    rec_rows = []
    cursor = 0

    for row in tqdm(rows_split, total=len(rows_split), desc=f"packing {split_name}"):
        npz_path = row["npz_path"]
        record_id = row.get("record_id", "")
        subject_id = row.get("subject_id", "")
        participant_id = row.get("participant_id", "")

        with np.load(npz_path, allow_pickle=False) as z:
            x = z["x"]  # (n,3000)
            y = z["y"]  # (n,)

            if x.ndim != 2 or x.shape[1] != EPOCH_LEN:
                raise RuntimeError(f"{split_name}: bad x shape {x.shape} in {npz_path}")
            if y.ndim != 1 or y.shape[0] != x.shape[0]:
                raise RuntimeError(f"{split_name}: bad y shape {y.shape} vs x {x.shape} in {npz_path}")

            n = int(x.shape[0])
            X[cursor:cursor+n] = x.astype(np.float32, copy=False)
            Y[cursor:cursor+n] = y.astype(np.int64, copy=False)

        rec_rows.append({
            "split": split_name,
            "record_id": record_id,
            "subject_id": subject_id,
            "participant_id": participant_id,
            "npz_path": npz_path,
            "start_epoch": cursor,
            "n_epochs": n,
            "end_epoch": cursor + n,
        })
        cursor += n

    if cursor != n_total:
        raise RuntimeError(f"{split_name}: wrote {cursor} != expected {n_total}")

    # flush
    del X, Y

    return rec_rows, {"split": split_name, "n_epochs": n_total, "x_path": x_path, "y_path": y_path}

def main():
    with open(MANIFEST, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    for col in ["npz_path", "split"]:
        if not rows or col not in rows[0]:
            have = list(rows[0].keys()) if rows else []
            raise ValueError(f"manifest missing column {col}. Have: {have}")

    _validate_manifest(rows)

    rows_all = []
    meta = {}

    for split in ["train", "val", "test"]:
        split_rows = [row for row in rows if row["split"] == split]
        if not split_rows:
            raise RuntimeError(f"manifest has no rows for split={split}")
        rec_rows, m = _pack_split(split_rows, split)
        rows_all.extend(rec_rows)
        meta[split] = m

    rec_csv = os.path.join(OUT_DIR, "records.csv")
    with open(rec_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
        writer.writeheader()
        writer.writerows(rows_all)

    meta_path = os.path.join(OUT_DIR, "packed_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("Wrote:")
    print(" ", meta_path)
    print(" ", rec_csv)
    for k,v in meta.items():
        print(f"{k}: {v['n_epochs']} epochs")

if __name__ == "__main__":
    main()
