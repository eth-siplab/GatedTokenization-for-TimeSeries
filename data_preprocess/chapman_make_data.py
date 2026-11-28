import os
import numpy as np
import pandas as pd

CSV_IN = os.environ.get("CHAPMAN_META_INPUT", "data/chapman/splits/chapman_4class_meta.csv")
CSV_OUT = os.environ.get("CHAPMAN_META", "data/chapman/splits/chapman_4class_meta_strat_patient.csv")
SEED = 1234

# SNOMED -> class id (edit if your mapping differs)
# From your earlier lookup:
# AFIB: 164889003
# SVT : 426761007
# SB  : 426177001
# SR  : 426783006
SNOMED_TO_CLASS = {
    164889003: 0,  # AFIB
    426761007: 1,  # SVT
    426177001: 2,  # Sinus Brady
    426783006: 3,  # Sinus Rhythm
}

def to_int_snomed(v):
    """Handles '4.26E+08' strings safely."""
    if pd.isna(v): 
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except Exception:
        return None

def main():
    df = pd.read_csv(CSV_IN)

    # pick the code source: prefer label_cod if present, else fall back to dx_set first element
    code = None
    if "label_cod" in df.columns:
        code = df["label_cod"].map(to_int_snomed)
    else:
        # dx_set looks like "{'426177001'}" -> pull digits
        code = df["dx_set"].astype(str).str.extract(r"(\d+)")[0].map(to_int_snomed)

    df["snomed"] = code
    df["y_class"] = df["snomed"].map(SNOMED_TO_CLASS)

    # keep only mapped rows
    df = df[df["y_class"].notna()].copy()
    df["y_class"] = df["y_class"].astype(int)

    # sanity: single label per record
    print("records kept:", len(df))
    print("class counts:\n", df["y_class"].value_counts().sort_index())

    # ---- patient-level labels (assumes each patient belongs to one class; if not, uses majority) ----
    pat = df.groupby("patient_id")["y_class"].agg(lambda s: int(s.value_counts().idxmax())).reset_index()
    pat = pat.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    y_pat = pat["y_class"].to_numpy()
    g_pat = pat["patient_id"].to_numpy()

    def check_all_classes(mask, name):
        present = set(y_pat[mask].tolist())
        missing = set(range(4)) - present
        if missing:
            raise RuntimeError(f"{name} missing classes: {sorted(missing)}")

    # ---- Try sklearn's StratifiedGroupKFold if available ----
    train_ids = val_ids = test_ids = None
    try:
        from sklearn.model_selection import StratifiedGroupKFold

        # First split off test (20%)
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(sgkf.split(np.zeros(len(pat)), y_pat, groups=g_pat))
        # pick fold 0 as test
        trval_idx, test_idx = folds[0]
        trval_pat = pat.iloc[trval_idx].reset_index(drop=True)
        test_pat  = pat.iloc[test_idx].reset_index(drop=True)

        # Then split train/val inside trval (val=10% overall => 12.5% of trval)
        y_trval = trval_pat["y_class"].to_numpy()
        g_trval = trval_pat["patient_id"].to_numpy()
        sgkf2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SEED)  # ~12.5%
        folds2 = list(sgkf2.split(np.zeros(len(trval_pat)), y_trval, groups=g_trval))
        tr_idx, va_idx = folds2[0]

        train_ids = set(trval_pat.iloc[tr_idx]["patient_id"])
        val_ids   = set(trval_pat.iloc[va_idx]["patient_id"])
        test_ids  = set(test_pat["patient_id"])

    except Exception as e:
        print("StratifiedGroupKFold unavailable or failed, using greedy splitter:", repr(e))

        rng = np.random.default_rng(SEED)
        classes = range(4)

        # target sizes at patient level
        n = len(pat)
        n_test = max(1, int(round(0.20 * n)))
        n_val  = max(1, int(round(0.10 * n)))
        n_train = n - n_test - n_val

        # desired class proportions from overall distribution
        overall = np.bincount(y_pat, minlength=4) / max(1, len(y_pat))

        splits = {"train": [], "val": [], "test": []}
        caps   = {"train": n_train, "val": n_val, "test": n_test}
        counts = {k: np.zeros(4, dtype=int) for k in splits}

        # sort patients by rarity of their class (place rare classes first)
        cls_counts = np.bincount(y_pat, minlength=4)
        order = np.argsort([cls_counts[c] for c in y_pat])  # rare-first

        def score(split_name, cls):
            # how much this assignment would move the split toward overall proportions
            after = counts[split_name].copy()
            after[cls] += 1
            frac = after / max(1, after.sum())
            return np.sum((frac - overall) ** 2)

        for idx in order:
            pid = g_pat[idx]
            cls = int(y_pat[idx])

            # candidate splits not full
            cand = [k for k in splits if len(splits[k]) < caps[k]]
            # prefer splits that are missing this class
            cand2 = [k for k in cand if counts[k][cls] == 0]
            if cand2:
                cand = cand2

            # pick split with best score
            best = min(cand, key=lambda k: score(k, cls))
            splits[best].append(pid)
            counts[best][cls] += 1

        # final sanity: all classes present
        for k in splits:
            mask = np.isin(g_pat, splits[k])
            check_all_classes(mask, k)

        train_ids = set(splits["train"])
        val_ids   = set(splits["val"])
        test_ids  = set(splits["test"])

    # ---- write record-level splits ----
    df["split"] = "train"
    df.loc[df["patient_id"].isin(val_ids), "split"] = "val"
    df.loc[df["patient_id"].isin(test_ids), "split"] = "test"

    # leakage check
    for a, b in [("train","val"), ("train","test"), ("val","test")]:
        sa = set(df[df.split==a]["patient_id"])
        sb = set(df[df.split==b]["patient_id"])
        inter = sa & sb
        assert not inter, f"leakage {a}-{b}: {list(inter)[:5]}"

    # class presence check on record-level
    for sp in ["train","val","test"]:
        present = set(df[df.split==sp]["y_class"].tolist())
        missing = set(range(4)) - present
        print(sp, "records=", (df.split==sp).sum(), "classes=", sorted(present), "missing=", sorted(missing))

    os.makedirs(os.path.dirname(CSV_OUT), exist_ok=True)
    df.to_csv(CSV_OUT, index=False)
    print("Wrote:", CSV_OUT)


if __name__ == "__main__":
    main()
