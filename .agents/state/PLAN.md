# DoubtNet Plan

Source of truth: `Documents/DoubtNet_2_Training_Plan_hy.pdf` (§10) and `Documents/DoubtNet_1_What_To_Do_hy.pdf`.
Allowed statuses: `todo` | `doing` | `done` | `blocked`.

## ISEF / Approval Gates (before any real data or training)

| # | Gate | Status | Notes |
|---|---|---|---|
| G1 | Research Plan written in future tense | todo | Must precede actual start date |
| G2 | Forms 1, 1A, 1B, 2A signed before Actual Start Date | todo | Do not commit signed forms |
| G3 | Written SRC answer: are BraTS/Synapse "public" data? | todo | Required before BraTS download |
| G4 | Check dataset licenses & terms (Figshare, BraTS) | todo | Record in `data/DATA_LOG.md` |
| G5 | Confirm national fair deadlines & EUCYS rules | todo | Open question in PDF 3 |

## Implementation Steps (PDF 2 §10)

| Step | Description | Status | Notes |
|---|---|---|---|
| 1 | Environment, repo layout, seeds, logbook, synthetic split & tests | done | CPU-only `.venv` (Python 3.14.4), `pytest` 7/7 passed on synthetic data |
| 2 | Data: Figshare `.mat` → `metadata.csv`, patient-level PID split, EDA | done | Extracted 3,064 slices / 233 patients (`data/split.csv` + `data/DATA_LOG.md` + `data/subset_10mb/` 9.52 MB). 0 PID overlap; balanced classes via `StratifiedGroupKFold`. *(Check ISEF/SRC date rule before international fair.)* |
| 3 | BraTS 2023 GLI & MEN: Synapse access, T1c slices (3 planes), preprocessing | blocked | Waiting for ISEF approval & Synapse access |
| 4 | Leakage check: perceptual hash (`imagehash`) Figshare ↔ BraTS | blocked | Depends on Steps 2 & 3 |
| 5 | Baseline ResNet-18, overfit sanity check on small subset | done | Trained 3 seeds (`42, 123, 2027`) on Kaggle Tesla T4 (`armenaslikyan/doubtnet-resnet18-baseline` v4). Deep Ensemble: `96.52%` Acc, `0.9604` Macro-F1, `0.0195` ECE. |
| 6 | ResNet-50 (and EfficientNet-B0 comparison), 3+ seeds, internal test | done | Three-seed Kaggle runs completed for ResNet-18, ResNet-50, and EfficientNet-B0; all 9 weights were verified locally. Deep Ensemble accuracy: 0.9652, 0.9696, and 0.9696, respectively. |
| 7 | External test on BraTS-GLI & BraTS-MEN, measure generalization gap | blocked | Kaggle v12 is running with GPU disabled. It prepared 13,445 slices and found 0 exact / 1 near-pHash overlap; ResNet-18 and ResNet-50 produced provisional pre-fix metrics, while EfficientNet was at 4,800 slices. Possible NIfTI orientation mismatch is unverified; mark all metrics pre-fix. Confirm ISEF approval before further data access, verify orientation visually, then rerun frozen evaluation. |
| 8 | Gap reduction and ablations (normalization, augmentation, domain adaptation) | blocked | Depends on Step 7 |
| 9 | Uncertainty: temperature scaling, MC Dropout (BN in eval), Deep Ensembles (5 models) | done | Evaluated on Figshare internal test (3-seed ResNet-18): Deep Ensemble ECE `0.0195`, AURC `0.0031`; Deep Ensemble+TS Error AUROC `0.9409`. |
| 10 | Explainability: Grad-CAM inside tumor mask + tumor masking/deletion test | done | Grad-CAM++ & mask deletion run on 6 gallery samples (`pointing_game_mean=0.0335`, `mask_deletion_drop_mean=-0.0032` — honest shortcut-learning warning). |
| 11 | Triage demo app (Streamlit/Gradio), threshold selected on val only | blocked | Depends on Step 9 |
| 12 | Final tables, figures, abstract (≤250 words), report, poster | todo | Bonus phase (small lesions: UCSF-BMSR/Yale/BraTS-METS) only if time remains |

## Cloud Training Rules

- Training does **not** run on the local laptop (CPU-only). It runs on **Google Colab or Kaggle**, started by CLI where possible.
- All source code stays local in this Git repository.
- Before closing a cloud session, download and verify locally: weights, logs, metrics, predictions, configs, and exact library versions.
- Training scripts must save resumable checkpoints (model, optimizer, scheduler, epoch, seed/RNG state) so interrupted runs can resume.
- When running long jobs via `google-colab-cli`, always set `--timeout` (the default command timeout is `30.0` seconds).
- Each cloud run must save its Python version and `pip freeze` output alongside the run's logs/metrics.

## Layout Note

PDF 2 §9 shows a flat `src/` folder (`prepare_figshare.py`, `models.py`, etc.). This repository follows `README.md` (`src/data`, `src/models`, `src/training`, `src/uncertainty`, `src/explain`, `src/utils`).
