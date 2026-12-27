# DoubtNet Data Provenance Log

> **Rule:** Never commit raw/processed image files (`.mat`, `.png`, `.nii`, `.zip`) to Git. Track only metadata provenance, checksums, and `data/split.csv`.

## 1. Figshare Brain Tumor Dataset (Internal Train / Val / Test)
- **Source / DOI:** `https://doi.org/10.6084/m9.figshare.1512427` (Version 8, Jun Cheng, posted 2024-12-21)
- **Download date:** 2026-12-25 (manual browser download for ASSF 2027 prototype; note ISEF SRC form timing rule before international submission)
- **Archive:** `data/raw/figshare/1512427.zip` (839 MB)
- **SHA-256:** `1774f31923bf88e363857bc1ff362d39e4e85733e3e5079e8b2d0bc632716417`
- **Contents:** 3,064 T1c MRI `.mat` slices from 233 patients (`glioma`: 1,426, `meningioma`: 708, `pituitary`: 930), `512×512` (`0.49 × 0.49 mm²/pixel`).
- **Tumor visibility audit:** Equivalent tumor diameter ranges from `9.0 mm` to `88.3 mm` (median `32.1 mm`); **0 slices < 5 mm** (all tumors are clearly visible; small <5 mm lesions belong to Phase 2).
- **Split (`data/split.csv`):** `StratifiedGroupKFold` (`seed=42`), 0 patient leakage across splits:
  - `train`: 163 patients, 2,143 images (`glioma`: 62 / 997, `meningioma`: 57 / 495, `pituitary`: 44 / 651)
  - `val`: 36 patients, 461 images (`glioma`: 14 / 215, `meningioma`: 13 / 107, `pituitary`: 9 / 139)
  - `test`: 34 patients, 460 images (`glioma`: 13 / 214, `meningioma`: 12 / 106, `pituitary`: 9 / 140)
- **Local balanced 10 MB subset (`data/subset_10mb/`, gitignored):** 27 patients (9 per class), 374 images, `9.52 MB`, 0 patient leakage.
- **Duplicate audit (`results/tables/data_audit.json`):** 0 exact cross-patient MD5 duplicates.

## 2. External Test (BraTS 2023 GLI & MEN)
- Status: BraTS archives were accessed in earlier Kaggle v9/v12 runs; no raw NIfTI files are retained locally. User confirmed all required approvals on 2026-12-27 for the CPU-only orientation audit. The audit will retain only a visual diagnostic and non-identifying case/header metadata, not dataset archives or NIfTI files.
- Approval record: **User-confirmed 2026-12-27** that all required ISEF/SRC approvals for this work are obtained. Signed forms are not stored in Git.
- Audit purpose: compare 5 glioma and 5 meningioma BraTS T1c cases in three raw-array planes with a proposed canonical-RAS view, tumor masks, and class-matched Figshare references. No model training or evaluation.
