import os
import ast
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


PTBXL_DIR = os.environ.get("PTBXL_RAW_DIR", "data/ptbxl/raw")     
OUT_DIR   = os.environ.get("PTBXL_NPZ_DIR", "data/ptbxl/npz")  

USE_500HZ = False   # False = use records100 (recommended)
FS = 500.0 if USE_500HZ else 100.0

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def bandpass(ecg, fs, low=0.5, high=40.0, order=4):
    nyq = 0.5 * fs
    sos = butter(order, [low/nyq, high/nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, ecg, axis=0)

def main():
    import wfdb

    db = pd.read_csv(os.path.join(PTBXL_DIR, "ptbxl_database.csv"))
    scp = pd.read_csv(os.path.join(PTBXL_DIR, "scp_statements.csv"), index_col=0)

    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)

    # Map SCP -> superclass
    stmt_to_super = {}
    for stmt, row in scp.iterrows():
        c = row["diagnostic_class"]
        if isinstance(c, str) and c in SUPERCLASSES:
            stmt_to_super[stmt] = c


    # ------------------------------------------------
    # Convert records
    # ------------------------------------------------
    os.makedirs(OUT_DIR, exist_ok=True)

    fname_col = "filename_hr" if USE_500HZ else "filename_lr"

    for i, row in db.iterrows():

        rel_path = row[fname_col]              # e.g. records100/00000/00001_lr
        rec_path = os.path.join(PTBXL_DIR, rel_path)

        out_name = os.path.basename(rel_path) + ".npz"
        out_path = os.path.join(OUT_DIR, out_name)

        if os.path.exists(out_path):
            continue

        # ---- load ECG ----
        sig, _ = wfdb.rdsamp(rec_path)        # (T, 12)
        sig = bandpass(sig, FS)               # basic clean
        ecg = sig.T.astype(np.float32)        # -> (12, T)

        # ---- labels (multi-hot 5) ----
        y = np.zeros(5, dtype=np.uint8)
        for stmt in row["scp_codes"].keys():
            c = stmt_to_super.get(stmt)
            if c is not None:
                y[SUPERCLASSES.index(c)] = 1

        if y.sum() == 0:
            continue   # skip records without these labels

        fold = int(row["strat_fold"])  # 1..10

        np.savez_compressed(out_path, ecg=ecg.astype(np.float16), y=y, fold=fold)

        if i % 500 == 0:
            print(f"{i}/{len(db)} done")

    print("DONE →", OUT_DIR)


if __name__ == "__main__":
    main()
