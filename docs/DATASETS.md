# Dataset preparation

Run commands from the repository root. Download the data from the providers and follow their access and use terms. Keep processed data in an ignored `data/` directory or point the loader to another location with the environment variable below. The table gives the input formats used by the training commands. Use pickle-backed files only from a trusted source.

| Dataset | Runner key and data location | Preparation or input format |
| --- | --- | --- |
| [IEEE Signal Processing Cup 2015](https://github.com/zhilinzhang/IEEE-SP-Cup-2015-PPG-Dataset) | `ieee_small`, `IEEE_SMALL_DIR` (default `data/IEEE_Small`) | Prepare `IEEE_Small.mat` with the MATLAB cell array `whole_dataset`. Its first two columns hold PPG windows and one-based heart-rate labels by subject. The paper uses 12 subjects and 200-sample windows. Start from the prepared MAT file. |
| [DaLiA](https://archive.ics.uci.edu/dataset/495/ppg-dalia) | `dalia`, `DALIA_DIR` (default `data/DaLiA`) | Prepare the legacy `dataDalia.pkl` with subject-indexed `data_activity`, `data_ecg`, `data_ppg`, and `data_bpm_labels`. The loader uses PPG and subtracts 30 from BPM labels. The UCI archive requires conversion to this format. Start from the prepared pickle. |
| [WildPPG](https://siplab.org/projects/WildPPG) | `wildppg`, `WILD_NPZ_DIR` (default `data/wildppg/ppg25`) | Supply 16 subject files `seg_*.npz`, ordered lexicographically to match the original subject index. Each file supplies 25 Hz `ppg` windows and matching `ibi_ecg_ms` arrays of ECG-derived intervals in milliseconds. The loader computes BPM and uses five fixed subject groups. See the PPG conversion commands below for windowed 128 Hz input. |
| [BIDMC](https://physionet.org/content/bidmc/1.0.0/) | `bidmc`, `BIDMC_NPZ_DIR_PPG25` (default `data/bidmc/ppg25`) | Supply 25 Hz subject files `seg_*_ppg25.npz` with `ppg` windows and corresponding `ibi_ecg_ms` arrays. The loader uses ten subject folds and heart-rate bins from 30 to 209 BPM. See the PPG conversion commands below. |
| [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | `ucihar`, `UCIHAR_RAW_DIR` (default `data/UCI HAR Dataset`) | Unpack the archive so the root has `train/` and `test/` with their inertial signal, label and subject files. The loader creates per-subject caches under `UCIHAR_CACHE_DIR` (default `data/ucihar_cache`). |
| [HHAR](https://archive.ics.uci.edu/dataset/344/hhar) | `hhar`, `HHAR_DIR` (default `data/HHAR`) | Place the raw CSVs in `Activity recognition exp/` under that root and run the preprocessing command below. The original loader reads `avtivity_data_acc_gyr_interp/` and windows the phone sensor streams at 50 Hz. |
| [USC-HAD](https://sipi.usc.edu/had/) | `usc`, `USC_DIR` (default `data/USC`) | Prepare `usc_data.mat` with `whole_dataset` containing 14 subject rows and columns of six-channel, 100-sample windows and one-based activity labels. Start from the prepared MAT file. |
| [Clemson Pedometer Evaluation](https://cecas.clemson.edu/~ahoover/pedometer/) | `clemson`, `CLEMSON_MAT_PATH` (default `data/clemson/clemson.mat`) | Supply the prepared MAT file with the `whole_data` cell array, one row per subject. Its first column holds 480-sample, 15 Hz wrist accelerometer magnitude windows in columns. Its second column gives the step count per window. The runner uses ten subject folds and 49 ordered output bins starting at 29 steps. |
| [PhysioNet/CinC Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/) | `cinc2017`, `CINC2017_NPZ_DIR` (default `data/cinc2017/npz30s`) | Supply normalized, padded single-lead windows as `A00001.npz` or `A00001_<window>.npz` with `x` shaped `(1, 9000)` and scalar integer `y` in `0..3`. The loader groups files by the record ID prefix. Use the converter below. Label IDs 0–3 represent normal, AF, other rhythm and noise. |
| [PTB-XL](https://physionet.org/content/ptb-xl/) | `ptbxl`, `PTBXL_NPZ_DIR` (default `data/ptbxl/npz`) | Supply one NPZ per ECG with a 100 Hz `ecg` array shaped `(12, 1000)`, a five-element multi-hot `y` in NORM, MI, STTC, CD, HYP order, and official `fold`. Use the WFDB converter below. |
| [Chapman ECG](https://physionet.org/content/ecg-arrhythmia/1.0.0/) | `chapman`, `CHAPMAN_META` and `CHAPMAN_NPZ_DIR` | Supply four-lead `(4, 1000)` signals (I, II, III, V2 at 100 Hz) in per-record NPZ files with key `x`. The metadata CSV must include `split`, integer `y_class`, and a `record_path` or `npz_path` column. The patient-level splitter is included. Start from prepared NPZ waveforms. |
| [Sleep-EDFx](https://physionet.org/content/sleep-edfx/1.0.0/) | `sleep`, `SLEEPEDFX_PACKED_DIR` (default `data/sleep-edfx/packed_sleepedf_fpzcz_100hz_30s`) | Use the Sleep Cassette EDF record and hypnogram pairs. The scripts below create a participant-level manifest and pack labeled, nonoverlapping 30-second Fpz–Cz epochs. |

The runner also supports `ieee_big`, the separate IEEE SPC split with domains 12–21. Its loader consumes an analogous `IEEE_Big.mat` in `IEEE_BIG_DIR` (default `data/IEEE_Big`). Use `ieee_small` for the 12-subject IEEE SPC comparison in Table 1.

## PPG window conversion

The resampler takes already segmented 128 Hz PPG windows with their ECG-derived interbeat intervals. For BIDMC, the MAT exporter accepts a segmented file containing the `segs` structure. Window segmentation and ECG peak detection are upstream of these commands.

```bash
python -m pip install -r requirements-preprocessing.txt
python -m data_preprocess.bidmc_mat2npz --mat data/bidmc/segments_8s_hop2s_bidmc.mat --out data/bidmc/npz128
python -m data_preprocess.save_wild_once data/bidmc/npz128 data/bidmc/ppg25
python -m data_preprocess.save_wild_once data/wildppg/npz128 data/wildppg/ppg25
```

## CinC 2017 and PTB-XL

Put the CinC recordings and `REFERENCE.csv` in `data/cinc2017/training2017`. Put the PTB-XL CSV files and `records100` in `data/ptbxl/raw`. Override those input directories with `CINC2017_RAW_DIR` and `PTBXL_RAW_DIR` if needed.

```bash
python -m pip install -r requirements-preprocessing.txt
python -m data_preprocess.save_cinc_once
python -m data_preprocess.save_ptb_once
```

## HHAR

```bash
python -m data_preprocess.data_preprocess_hhar
```

The script creates the intermediate directories below `HHAR_DIR`. The loader holds out a source subject for validation.

## Chapman

Create metadata from the labeled records. The splitter expects `patient_id` and a SNOMED field `label_cod` or `dx_set`, plus a record-path column for model training. It uses seed 1234. If the original patient manifest is available, point `CHAPMAN_META` to it directly.

```bash
export CHAPMAN_META_INPUT="$PWD/data/chapman/splits/chapman_4class_meta.csv"
export CHAPMAN_META="$PWD/data/chapman/splits/chapman_4class_meta_strat_patient.csv"
export CHAPMAN_NPZ_DIR="$PWD/data/chapman/npz_4lead_100hz_10s"
python -m data_preprocess.chapman_make_data
```

For `record_path`, use the original WFDB path with the `WFDBRecords/` portion. The loader replaces slashes in that portion with underscores to obtain the NPZ filename. A portable manifest can instead use `npz_path` relative to `CHAPMAN_NPZ_DIR`.

## Sleep-EDFx

The default layout is `data/sleep-edfx/sleep-cassette/*-PSG.edf` and `*-Hypnogram.edf`. The builder assigns participants to 60% train, 20% validation, and 20% test using seed 42. The packer checks for participants crossing those splits.

```bash
python -m data_preprocess.build_sleepedf_cassette --root data/sleep-edfx
python -m data_preprocess.make_edf
```

For another root, pass it to the builder and set `SLEEPEDFX_EPOCH_MANIFEST` and `SLEEPEDFX_PACKED_DIR` before packing and training. `python -m data_preprocess.rebuild_sleepedf_manifest --help` describes the recovered utility for repartitioning an existing manifest.
