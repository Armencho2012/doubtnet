# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Hydrogen (XHigh)

## Current step
- Option A complete (`done`): Figshare processed (3,064 slices, 233 patients), full `data/split.csv` + balanced `9.52 MB` subset (`data/subset_10mb/`) built with 0 PID leakage, `data/DATA_LOG.md` recorded. Ready for **Option B** (cloud GPU CLI setup).

## Done and verified
- Excluded `cvind.mat` index file in `src/data/prepare_figshare.py`.
- Processed `data/raw/figshare/1512427.zip` (SHA-256 `1774f319...16417`):
  - 3,064 images, 233 patients, 0 exact cross-patient MD5 duplicates.
  - Full `data/split.csv` (`StratifiedGroupKFold`, seed 42): train 163 pts (2,143 imgs), val 36 pts (461 imgs), test 34 pts (460 imgs).
  - Balanced subset `data/subset_10mb/`: 27 patients (9 per class), 374 images, `9.52 MB`.
  - Measured tumor equivalent diameter: min `9.0 mm`, median `32.1 mm`, max `88.3 mm` (`0` slices < 5 mm) — confirms Figshare tumors are large and visible, not hidden 1 mm lesions.
  - `check_no_patient_leakage` verified on both `data/split.csv` and `data/subset_10mb/split.csv`.
- Verification: `.venv/bin/python -m pytest -v` passed on all unit/smoke suites (`25 passed`).

## In progress
- Waiting on user choice for Option B: install & set up **Kaggle CLI** or **Colab CLI** (`google-colab-cli`).

## Exact next action
1. User chooses **Kaggle CLI** or **Colab CLI** (and provides `~/.kaggle/kaggle.json` or signs into Google).
2. Launch remote GPU training on cloud (never on local laptop).

## Plan of the previous agent and why
- Completed Option A (real Figshare prep + balanced 10 MB subset) without running any training locally, and documented provenance in `data/DATA_LOG.md`.

## Failed attempts (do not repeat)
- Never pass `cvind.mat` to `load_figshare_mat` (skipped explicitly in `prepare_figshare.py`).

## Open questions for the humans
- Option B: set up **Kaggle CLI** or **Colab CLI**?

## Last commit hash
- Base before this commit: `2a8d28a`
