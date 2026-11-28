import argparse
import csv
import os
import random
from collections import Counter, defaultdict


DEFAULT_INPUT = (
    "data/sleep-edfx/"
    "manifest_epochs_npz.csv"
)


def _participant_id(subject_id: str) -> str:
    subject_id = str(subject_id)
    if not subject_id.startswith("SC") or len(subject_id) < 2:
        raise ValueError(f"unexpected cassette subject_id: {subject_id}")
    return subject_id[:-1]


def _compute_split_counts(n_subjects: int) -> tuple[int, int, int]:
    n_train = int(round(0.6 * n_subjects))
    n_val = int(round(0.2 * n_subjects))
    n_test = n_subjects - n_train - n_val
    return n_train, n_val, n_test


def _assign_subject_splits(participants: list[str], seed: int) -> dict[str, str]:
    shuffled = sorted(participants)
    random.Random(seed).shuffle(shuffled)

    n_train, n_val, n_test = _compute_split_counts(len(shuffled))
    split_order = (
        ["train"] * n_train +
        ["val"] * n_val +
        ["test"] * n_test
    )
    return dict(zip(shuffled, split_order))


def _filter_cassette_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for row in rows:
        record_id = str(row.get("record_id", ""))
        subject_id = str(row.get("subject_id", ""))
        if not record_id.startswith("SC") or not subject_id.startswith("SC"):
            continue
        out.append(dict(row))
    return out


def rebuild_manifest(input_csv: str, output_csv: str, seed: int):
    with open(input_csv, "r", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())

    rows = _filter_cassette_rows(rows)
    if not rows:
        raise RuntimeError("no cassette rows found in source manifest")

    if "participant_id" not in fieldnames:
        fieldnames.append("participant_id")

    by_participant = defaultdict(list)
    for row in rows:
        pid = _participant_id(row["subject_id"])
        row["participant_id"] = pid
        by_participant[pid].append(row)

    split_by_participant = _assign_subject_splits(list(by_participant.keys()), seed=seed)

    rebuilt_rows = []
    for pid, participant_rows in by_participant.items():
        split = split_by_participant[pid]
        for row in sorted(participant_rows, key=lambda r: r["record_id"]):
            row["split"] = split
            rebuilt_rows.append(row)

    overlap_check = defaultdict(set)
    for row in rebuilt_rows:
        overlap_check[row["split"]].add(row["participant_id"])
    for split_a, split_b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = overlap_check[split_a] & overlap_check[split_b]
        if overlap:
            raise RuntimeError(f"participant leakage between {split_a} and {split_b}: {sorted(overlap)}")

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rebuilt_rows)

    subject_counts = Counter(split_by_participant.values())
    night_counts = Counter(row["split"] for row in rebuilt_rows)
    print(f"wrote {output_csv}")
    print(f"participants: {dict(subject_counts)}")
    print(f"records: {dict(night_counts)}")
    one_night = sorted(pid for pid, recs in by_participant.items() if len(recs) == 1)
    if one_night:
        print(f"participants with one night: {one_night}")


def main():
    parser = argparse.ArgumentParser(
        description="Rebuild Sleep-EDFx cassette manifest with strict subject-level 6/2/2 split."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_INPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backup", default="")
    args = parser.parse_args()

    if args.backup:
        with open(args.input, "r", newline="") as src, open(args.backup, "w", newline="") as dst:
            dst.write(src.read())

    rebuild_manifest(args.input, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
