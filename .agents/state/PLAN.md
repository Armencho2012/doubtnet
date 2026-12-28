# DoubtNet Plan

Source of truth: `Documents/DoubtNet_2_Training_Plan_hy.pdf` (§10) and `Documents/DoubtNet_1_What_To_Do_hy.pdf`.
Allowed statuses: `todo` | `doing` | `done` | `blocked`.

## ISEF / Approval Gates (before any real data or training)

| # | Gate | Status | Notes |
|---|---|---|---|
| G1 | Research Plan written in future tense | todo | The user confirmed approvals on 2026-12-27. Existing logbook says the plan was drafted after experiments, so the required pre-start timing still needs fair/SRC clarification. |
| G2 | Forms 1, 1A, 1B, 2A signed before Actual Start Date | done | User confirmed all required approvals on 2026-12-27; signed forms remain outside Git. |
| G3 | Written SRC answer: are BraTS/Synapse "public" data? | done | User confirmed required SRC/ISEF approvals on 2026-12-27. |
| G4 | Check dataset licenses & terms (Figshare, BraTS) | todo | Record in `data/DATA_LOG.md` |
| G5 | Confirm national fair deadlines & EUCYS rules | todo | Open question in PDF 3 |

## Implementation Steps (PDF 2 §10)

| Step | Description | Status | Notes |
|---|---|---|---|
| 1 | Environment, repo layout, seeds, logbook, synthetic split & tests | done | CPU-only `.venv` (Python 3.14.4), `pytest` 7/7 passed on synthetic data |
| 2 | Data: Figshare `.mat` → `metadata.csv`, patient-level PID split, EDA | done | Extracted 3,064 slices / 233 patients (`data/split.csv` + `data/DATA_LOG.md` + `data/subset_10mb/` 9.52 MB). 0 PID overlap; balanced classes via `StratifiedGroupKFold`. *(Check ISEF/SRC date rule before international fair.)* |
| 3 | BraTS 2023 GLI & MEN: Synapse access, T1c slices (3 planes), preprocessing | done | Post-fix Kaggle run verified the same 5 GLI + 5 MEN v14 cases directly from NIfTI. The L/P/S → R/A/S codes, paired image/seg geometry, and all three approved transforms passed before inference. |
| 4 | Leakage check: perceptual hash (`imagehash`) Figshare ↔ BraTS | done | Post-fix: 0 exact MD5 overlaps; all 18 pHash-distance-4 pairs were visually reviewed and none appeared to be the same underlying slice. This clears the flagged candidates, not all possible near-duplicates. Aggregate review: `results/tables/brats_phash_visual_review_postfix.json`. |
| 5 | Baseline ResNet-18, overfit sanity check on small subset | done | Trained 3 seeds (`42, 123, 2027`) on Kaggle Tesla T4 (`armenaslikyan/doubtnet-resnet18-baseline` v4). Deep Ensemble: `96.52%` Acc, `0.9604` Macro-F1, `0.0195` ECE. |
| 6 | ResNet-50 (and EfficientNet-B0 comparison), 3+ seeds, internal test | done | Three-seed Kaggle runs completed for ResNet-18, ResNet-50, and EfficientNet-B0; all 9 weights were verified locally. Deep Ensemble accuracy: 0.9652, 0.9696, and 0.9696, respectively. |
| 7 | External test on BraTS-GLI & BraTS-MEN, measure generalization gap | done (CPU) | Post-fix inference covered 13,445 slices / 2,247 patients. Deep-ensemble accuracy: ResNet-18 58.5%, ResNet-50 68.6%, EfficientNet-B0 61.5%; ResNet-50 patient-bootstrap 95% CI 67.0–70.2%. Added a three-seed uncalibrated softmax baseline and paired 1,000-draw patient-bootstrap CIs for every method pair; see `results/tables/brats_method_comparisons_postfix.json`. Prediction exports and raw logs are saved locally; v9/v12 remain pre-fix. |
| 8 | Gap reduction and ablations (normalization, augmentation, domain adaptation) | done | `resnet50_fg_aug` (foreground-only norm + train-only domain-shift aug, 3 seeds) trained on Colab T4 and evaluated on BraTS (`13,445` slices / `2,247` patients): external Acc improved from `68.6%` (`67.0–70.2%`) to `75.08%` (`73.71–76.44%` Deep Ensemble) / `75.20%` (`73.83–76.58%` TS), `0.0` pituitary FPR. |
| 9 | Uncertainty: temperature scaling, MC Dropout (BN in eval), Deep Ensembles (5 models) | done | Evaluated on Figshare internal test (3-seed ResNet-18): Deep Ensemble ECE `0.0195`, AURC `0.0031`; Deep Ensemble+TS Error AUROC `0.9409`. |
| 10 | Explainability: Grad-CAM inside tumor mask + tumor masking/deletion test | done | Grad-CAM++ & mask deletion run on 6 gallery samples (`pointing_game_mean=0.0335`, `mask_deletion_drop_mean=-0.0032` — honest shortcut-learning warning). |
| 11 | Triage demo app (Streamlit/Gradio), threshold selected on val only | done | App prefers real `data/subset_10mb` Figshare samples, defaults to DOCX val-selected entropy thresholds `0.51` / `0.5732`, shows numeric class probabilities, warns it cannot detect healthy/no-tumor scans, auto-maps three trained backbones to their run folders, hides untrained ConvNeXt-Tiny, and reports missing weights without falling back to random weights. |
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

## Repository Maintenance

| Date | Task | Status | Notes |
|---|---|---|---|
| 2026-12-27 | Share the Streamlit skill across agents | done | Replaced `.claude/skills/developing-with-streamlit` symlink and `.agents/skills/developing-with-streamlit` venv symlink with a portable `.agents/skills/developing-with-streamlit/` copy; removed `.claude/`. |
| 2026-12-27 | Prepare ResNet-50 GPU smoke test | awaiting approval | Added a synthetic-data one-epoch GPU smoke script that checks AMP, optimizer steps, and checkpoint reload. Must not run without user approval; no real data or DOCX is touched. |
| 2026-12-27 | Remove Copilot commit co-author trailer | done | Removed the only Copilot co-author trailer from remote commit history; force-with-lease updated `main` to `908bb37`. Verified the full tracked tree stayed identical and GitHub's contributors API now lists only Armen. Local result commits were rebased onto the cleaned history; uncommitted workspace changes were preserved. |
| 2026-12-27 | Prepare Colab GPU pipeline notebook | done | Antigravity created a 13-cell notebook; Cell 4 runs inline synthetic ResNet-50 GPU smoke using the public repo registry. Cell 6 supports Colab Secrets or restricted Drive `.env`, prints only presence. JSON/code-cell syntax checks pass; no tests or GPU run by Codex. `RUN_FULL_PIPELINE` remains `False`; enabling it runs all three backbones × 3 seeds before frozen BraTS eval. |
| 2026-12-28 | Update bilingual website and README | done | Verified displayed Deep Ensemble values against four Figshare summaries and two BraTS external-evaluation JSONs. Updated `docs/index.html` and `README.md`; diff whitespace check passed. No staging, commit, or deployment. |
