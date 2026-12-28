# DoubtNet Logbook

Add one entry per work session, newest at the bottom. Do not rewrite old entries. If something was wrong, add a correction in a new entry. Record failures too.

## Template

```
## YYYY-MM-DD, name
Done:
Why:
Result:
Problems:
AI help:
Next:
```

## 2026-12-25, Armen

**Done:**
- Reviewed the project goal: tumor type classification with uncertainty estimation and triage.
- Added README.md, LICENSE, .gitignore, CONTRIBUTING.md, SECURITY.md and LOGBOOK.md.
- Initialized the local Git repository and made the first commit.

**Why:** To set up a reproducible, shared repository before coding.

**Result:** Local commit created. Push to GitHub not yet successful.

**Problems:**
- `.gitignore` was first saved without the leading dot. Fixed by renaming it.
- First push failed because there was no commit yet.
- Later pushes failed with a hash algorithm error. The local repo is SHA-1, so the plan is to recreate the GitHub repo as SHA-1.

**AI help:** Claude drafted the repository files and helped troubleshoot Git.

**Open decisions:**
- Team roles (proposed in CONTRIBUTING.md, not confirmed).
- License (MIT drafted, team agreement needed).

**Next:**
- Push to GitHub.
- Check ISEF forms and Research Plan status before starting experiments.
- Check dataset pages, access and licenses.

## 2026-12-25, Armen (with Antigravity)

**Done:**
- Set up agent memory: `AGENTS.md`, `CLAUDE.md`, `.agents/state/PLAN.md`, `.agents/state/CHECKPOINT.md`.
- Created three project skills in `.agents/skills/`: `session-handoff`, `leakage-check`, `explain-to-judges`.
- Inspected `https://github.com/anthropics/skills` (`pdf` and `skill-creator`) at commit `719bc4d770751e89b8937629f83a2f87bcdef070` in a scratch folder (not copied yet — awaiting user review of license files and script lists).
- Created the `README.md` folder structure with `.gitkeep` in empty tracked folders and `__init__.py` files under `src/`. Left `Code/` untouched.
- Created `.venv` with Python `3.14.4` and CPU-only PyTorch (`torch==2.16.0+cpu`), pinned dependencies in `requirements.txt`.
- Added `src/utils/seed.py`, `src/data/make_split.py`, and `tests/test_split.py` (synthetic metadata only).

**Why:** To make multi-session AI work reproducible and complete Step 1 (environment, seed helper, patient-level split, and automated leakage tests) before any real data is touched.

**Result:** `.venv/bin/python -m pytest -v` passed (7 passed in 4.51s). No real datasets downloaded or used.

**Problems:** None. Python `3.14.4` had official CPU wheels for `torch==2.16.0+cpu`, so no fallback to Python 3.12 was needed.

**AI help:** Antigravity (Gemini Helium (Medium)) drafted the agent memory files, local skills, Step 1 scripts, tests, and ran verification.

**Next:**
- Review and approve copying `pdf` and `skill-creator` skills (then record in `.agents/skills/SOURCES.md` and `.gitignore`).
- Complete ISEF/SRC approvals (Gates G1–G5 in `.agents/state/PLAN.md`) before downloading Figshare or BraTS.

## 2026-12-25, Armen (with Antigravity) — Follow-up

**Done:**
- Copied approved `pdf` and `skill-creator` skills from `https://github.com/anthropics/skills` (commit `719bc4d770751e89b8937629f83a2f87bcdef070`) into `.agents/skills/`, recorded them in `.agents/skills/SOURCES.md`, and added them to `.gitignore`. Did not run any of their scripts.
- Separated dependencies into `requirements.txt` (shared, no `torch` — safe for Kaggle/Colab), `requirements-cpu.txt` (`torch==2.16.0+cpu` with PyTorch CPU index), and `requirements-gpu.txt` (`torch==2.16.0`).
- Documented CPU, local GPU, and Kaggle/Colab setup in `README.md`.
- Added note to `.agents/state/PLAN.md` (Step 2) to check class balance across `train`/`val`/`test` after loading real data because `GroupShuffleSplit` does not stratify.

**Why:** So teammates on CPU/GPU laptops and Kaggle/Colab can install dependencies cleanly, and to avoid forgetting that `GroupShuffleSplit` is not stratified.

**Result:** Clean install of `requirements-cpu.txt` in a fresh temporary venv (`/tmp/doubtnet-cpu-test-venv`, removed after test) succeeded with `torch==2.16.0+cpu` and `pytest -v` passed (7 passed in 3.80s).

**Problems:**
- `uv pip install -r requirements-cpu.txt` initially failed because PyTorch's CPU index mirrors older versions of `filelock` and `uv` stops at the first index unless `--index-strategy unsafe-best-match` is passed. Documented the working flag in both `requirements-cpu.txt` and `README.md`.

**AI help:** Antigravity (Gemini Helium (Medium)) copied the approved skills, split requirements, ran the temp-venv verification, and updated docs/state.

**Next:**
- Complete ISEF/SRC approvals (Gates G1–G5) before starting Step 2.
- Ask before pushing local commits to GitHub.

## 2026-12-25, Armen (with Antigravity) — Safe CPU install & cloud rules

**Done:**
- Removed the duplicate `.agents/skills/pdf/` and `.agents/skills/skill-creator/` lines in `.gitignore`.
- Replaced `--extra-index-url` / `unsafe-best-match` with a safe two-step CPU install in `requirements-cpu.txt` and `README.md` (`requirements.txt` from PyPI, then `torch==2.16.0+cpu` from `--index-url https://download.pytorch.org/whl/cpu` with `--no-deps`).
- Recorded cloud-training rules in `AGENTS.md` and `.agents/state/PLAN.md` (no training on laptop; Colab/Kaggle via CLI where possible; local Git stays source of truth; download & verify weights, logs, metrics, predictions, configs, and library versions before closing session; resumable checkpoints).
- Researched official `google-colab-cli` vs. Kaggle CLI docs (no install, login, or upload) and compared our pinned versions against published Colab runtime snapshots and Kaggle `docker-python`.

**Why:** Avoid `unsafe-best-match` dependency-confusion risk, document cloud execution safety rules before any training code is written, and check cloud environment compatibility without guessing or downgrading.

**Result:** Fresh temp-venv install (`/tmp/doubtnet-cpu-safe-test`, removed after test) succeeded: `uv pip check` reported `Checked 25 packages in 0.92ms / All installed packages are compatible`, and `pytest -v` passed (`7 passed in 4.22s`).

**Problems:** None. Exact live Kaggle container package versions could not be verified without running a Kaggle notebook.

**AI help:** Antigravity (Gemini Helium (Medium)) updated configs/docs, ran the temp-venv verification, and summarized official CLI docs and version snapshots.

**Next:**
- Decide whether to add a separate cloud requirements file (no local downgrades).
- Complete ISEF/SRC approvals (Gates G1–G5) before Step 2 or any cloud login/data upload.

## 2026-12-25, Armen (with Antigravity) — Phase 1: Data Engine & Configs

**Done:**
- Pinned and verified `torchvision==0.29.2+cpu`, `pyyaml`, `h5py`, `pillow`, `matplotlib`, `imagehash`, `streamlit` via the two-step safe CPU install (`uv pip check` compatible across 61 packages).
- Added configs: `configs/smoke_test.yaml`, `configs/resnet18_baseline.yaml`, `configs/efficientnet_b0.yaml`.
- Built Data Engine: `src/data/preprocess.py`, `src/data/prepare_figshare.py` (v7 + v7.3 HDF5 `.mat` parsing, cross-patient duplicate audit, synthetic smoke generator), `src/data/dataset.py`, and added `StratifiedGroupKFold` option to `src/data/make_split.py`.
- Added `tests/test_data.py` (5 new tests on synthetic `.mat` files and synthetic slices; no real data downloaded or trained locally).

**Why:** Establish zero-leakage preprocessing, aspect-preserving letterbox padding, cross-patient hash auditing, and class-stratified patient splits.

**Result:** `.venv/bin/python -m pytest -v` passed (12 passed in 5.52s).

**Problems:** None.

**AI help:** Antigravity (Gemini Hydrogen (XHigh)) implemented and verified the Phase 1 data engine and tests.

**Next:**
- Phase 2: Build model registry (`ResNet-18/50`, `EfficientNet-B0`, `ConvNeXt-Tiny`, MC Dropout) and resumable multi-seed training engine + tests, then push to GitHub.

## 2026-12-25, Armen (with Antigravity) — Phase 2: Model Registry & Resumable Trainer

**Done:**
- Built `src/models/registry.py` supporting `resnet18`, `resnet50`, `efficientnet_b0`, and `convnext_tiny` with configurable Dropout heads and `enable_mc_dropout` (keeps BatchNorm/LayerNorm frozen in `eval`).
- Built `src/training/train.py` with mixed-precision support, resumable `last.pt` & `best.pt` checkpoints (saving optimizer, scheduler, scaler, epoch, and Python/NumPy/PyTorch RNG states), `env_info.json` (`python --version` + `pip freeze`), MC Dropout prediction export, and a strict CPU guard preventing non-smoke training on the local laptop.
- Added `tests/test_models_and_training.py`.

**Why:** Ensure training can resume safely on Colab/Kaggle 12h limits, never mixes BatchNorm stats during MC Dropout, and strictly guards against accidental local CPU training.

**Result:** `.venv/bin/python -m pytest -v` passed (19 passed in 17.43s).

**Problems:** Fixed duplicate `labels` keyword argument during `np.savez_compressed` prediction saving.

**AI help:** Antigravity (Gemini Hydrogen (XHigh)) wrote and verified Phase 2 modules and tests.

**Next:**
- Phase 3: Uncertainty suite (ECE, AURC/E-AURC, Temperature Scaling, Deep Ensemble decomposition), Grad-CAM++ + Pointing Game/IoU, and 300-DPI publication plots.

## 2026-12-25, Armen (with Antigravity) — Phase 3: Uncertainty, Explainability & Visuals

**Done:**
- Built `src/uncertainty/metrics.py` (ECE equal/adaptive, Brier, NLL, AURC/E-AURC, Error AUROC, 3-tier clinical triage simulation, Predictive/Expected Entropy + Mutual Information decomposition).
- Built `src/uncertainty/calibrate.py` (val-only Temperature Scaling + multi-seed comparison across Softmax, TS, MC Dropout, Deep Ensemble, and Deep Ensemble + TS).
- Built `src/explain/gradcam.py` (Grad-CAM++, Energy-Based Pointing Game, CAM-vs-Mask IoU, tumor mask deletion shortcut check).
- Built `src/utils/viz.py` (5 publication-grade 300-DPI colorblind-safe plots).
- Added `tests/test_uncertainty_and_explain.py`.

**Why:** Quantify calibration, selective triage trade-offs, epistemic vs. aleatoric uncertainty, and whether the model focuses on tumors rather than background artifacts.

**Result:** `.venv/bin/python -m pytest -v` passed (22 passed in 19.20s).

**Problems:** None (used `np.trapezoid` for NumPy 2.5 compatibility).

**AI help:** Antigravity (Gemini Hydrogen (XHigh)) built and tested Phase 3 modules.

**Next:**
- Phase 4: Build evaluation runner, safe `.docx` report updater, Streamlit clinical triage app, Colab/Kaggle GPU runner notebook, and run end-to-end synthetic `--smoke-test`.

## 2026-12-25, Armen (with Antigravity) — Phase 4: Evaluation, Triage App, Report Exporter & Cloud GPU Runner

**Done:**
- Built `src/uncertainty/evaluate.py` (orchestrates multi-seed comparison, Grad-CAM++ mask audit, failure/uncertainty gallery, and 5 300-DPI figures).
- Built `src/utils/export_report.py` (LaTeX benchmark exporter + safe `update_docx_copy` creating `*_UPDATED.docx` with metrics and embedded PNGs).
- Built `app/triage_app.py` (Streamlit interactive clinical triage workstation).
- Built `notebooks/doubtnet_gpu_runner.py` and `notebooks/doubtnet_gpu_runner.ipynb` (Colab/Kaggle GPU runner with zip export).
- Added `tests/test_end_to_end_smoke.py` and updated `README.md` usage instructions.

**Why:** Deliver the full end-to-end DoubtNet architecture verified on synthetic data locally, ready for one-click 3-seed GPU execution on Colab/Kaggle.

**Result:** `.venv/bin/python -m pytest -v` passed (**24 passed in 33.47s**). No real data downloaded and no real training run on the local laptop.

**Problems:** None.

**AI help:** Antigravity (Gemini Hydrogen (XHigh)) built and verified Phase 4 end-to-end.

**Next:**
- Run `notebooks/doubtnet_gpu_runner.ipynb` on Google Colab or Kaggle GPU to train 3 seeds on real Figshare data and download `doubtnet_gpu_artifacts.zip`.
- Extract results locally, review generated figures and `*_UPDATED.docx`, and demo via `streamlit run app/triage_app.py`.

## 2026-12-25, Armen (with Antigravity) — Balanced 10 MB Subset Builder

**Done:**
- Updated `src/data/prepare_figshare.py` (`extract_local_zips`) to automatically unzip browser-downloaded archives in `data/raw/figshare/`.
- Created `src/data/make_subset.py` (`create_balanced_subset`) to build a class-balanced, patient-level ~10 MB subset (`data/subset_10mb/`) with zero PID overlap.
- Added `test_create_balanced_subset_preserves_classes_and_budget` in `tests/test_data.py`.

**Why:** Prepare seamless creation of a balanced ~10 MB local subset once the user downloads Figshare `.zip` archives via browser (since `ndownloader.figshare.com` returns 403 to automated scripts).

**Result:** `.venv/bin/python -m pytest -v` passed (**25 passed in 36.62s**). `data/raw/` remains empty until user download.

**Problems:** Figshare `.zip` URLs returned `HTTP 403 Forbidden` to automated `HEAD`/`GET Range` checks.

**AI help:** Antigravity (Gemini Hydrogen (XHigh)) built and tested the subset builder.

**Next:**
- User places Figshare `.zip` files in `data/raw/figshare/` and chooses **Kaggle CLI** or **Colab CLI** for remote GPU training.

## 2026-12-25, Armen (with Antigravity) — Option A: Figshare Ingestion, Split & Balanced 10 MB Subset

**Done:**
- Fixed `prepare_figshare.py` to skip `cvind.mat` (Figshare's fold index file).
- Extracted and preprocessed `data/raw/figshare/1512427.zip` (3,064 slices, 233 patients; SHA-256 `1774f31923bf88e363857bc1ff362d39e4e85733e3e5079e8b2d0bc632716417`).
- Generated `data/split.csv` (StratifiedGroupKFold, seed 42), `results/tables/data_audit.json`, and `data/DATA_LOG.md`.
- Built balanced local subset `data/subset_10mb/` (27 patients — 9 per class, 374 images, 9.52 MB, 0 PID leakage).
- Measured tumor sizes: min 9.0 mm, median 32.1 mm, max 88.3 mm (0 slices < 5 mm).

**Why:** Complete Option A data preparation for ASSF 2027 prototype and verify tumor visibility and zero patient leakage before remote GPU training.

**Result:** Both `data/split.csv` and `data/subset_10mb/split.csv` passed `check_no_patient_leakage`. Exact cross-patient MD5 duplicates: 0. No training run on laptop.

**Problems:** `cvind.mat` lacked `cjdata` and caused a `KeyError` on the first pass; skipped explicitly.

**AI help:** Antigravity (Gemini Hydrogen (XHigh)) ran data preparation, duplicate/tumor-size audit, and updated `DATA_LOG.md`.

**Next:**
- Option B: Set up **Kaggle CLI** or **Colab CLI** and run GPU training in the cloud.

## 2026-12-25, Armen (with Antigravity) — Kaggle Run v1 Failure & Fix

**Done:**
- Uploaded private processed Figshare dataset (`armenaslikyan/doubtnet-figshare-processed`) and pushed private Tesla T4 GPU kernel (`armenaslikyan/doubtnet-resnet18-baseline` v1).
- Diagnosed failure in Kaggle v1 (`Python 3.13.16`, `PyTorch 2.11.0+cu130`, `Tesla T4`): `23 passed, 1 failed` in `pytest`.
- Fixed `_restore_rng_state` in `src/training/train.py` to move restored CPU/CUDA RNG state tensors explicitly to `cpu` (`dtype=torch.uint8`).

**Why:** On GPU, `torch.load(..., map_location="cuda:0")` moved the saved `rng_state["torch"]` tensor onto `cuda:0`, causing `torch.set_rng_state()` to raise `TypeError: RNG state must be a torch.ByteTensor`.

**Result:** Fixed locally; re-testing and pushing v2 to Kaggle GPU.

**Problems:** Real GPU hardware caught a bug invisible on CPU-only tests (also worth noting in the ASSF 2027 Problems & Solutions section).

**AI help:** Antigravity (Gemini Hydrogen (Medium)) diagnosed the Kaggle CUDA traceback and patched `_restore_rng_state`.

**Next:**
- Push fix to GitHub, re-run Kaggle kernel v2 on Tesla T4, and download verified outputs.

## 2026-12-25, Armen (with Antigravity) — Kaggle 3-Seed ResNet-18 Baseline Complete

**Done:**
- Completed Kaggle Tesla T4 GPU training (`armenaslikyan/doubtnet-resnet18-baseline` v4) across 3 seeds (`42, 123, 2027`) on full Figshare (3,064 slices, 233 patients).
- Downloaded and verified `doubtnet_gpu_artifacts.zip` (711 MB) locally into `results/runs/resnet18_baseline/`.
- Copied `ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx` (2.2 MB) to `docs/submission/`.

**Why:** Obtain real, reproducible 3-seed baseline + uncertainty + Grad-CAM++ results for the ASSF 2027 prototype without training on the local CPU laptop.

**Result:**
- Deep Ensemble: **96.52% Accuracy**, **0.9604 Macro-F1**, **0.0195 ECE**, **0.0031 AURC**.
- Deep Ensemble + TS: **0.9409 Error Detection AUROC**.
- Grad-CAM++ audit (`6` gallery samples): `pointing_game_mean = 0.0335`, `mask_deletion_drop_mean = -0.0032` (honest finding: model may rely on surrounding context, motivating external BraTS testing).

**Problems:** Kaggle v3 failed because Kaggle auto-extracts dataset `.zip`s; fixed `data_root` auto-detection in v4.

**AI help:** Antigravity (Gemini Hydrogen (Low)) monitored Kaggle v4, downloaded/verified artifacts, and updated state/docs.

**Next:**
- Demo live via `.venv/bin/streamlit run app/triage_app.py`.
- Review `docs/submission/ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx`.

## 2026-12-25, Armen (with Antigravity) — Post-Run Audit (Pointing Game, Bootstrap 95% CIs, Leakage & DOCX Trace)

**Done:**
- **1. Pointing Game & 6 Grad-CAM++ overlays:** Inspected `gradcam_vs_mask_grid.png` and `src/explain/gradcam.py`. Visually, all 6 Grad-CAM++ heatmaps peak on the tumor, and masks are aligned. `pointing_game_mean = 0.0335` is small because `sum(cam * mask) / sum(cam)` divides a broad 7×7-upsampled heatmap (~30–40% of image) against a small tumor mask (~1–3% of image).
- **2. Patient-level bootstrap 95% CIs (`1,000` resamples over `34` test patients):** Saved `results/runs/resnet18_baseline/tables/bootstrap_95ci.json`:
  - Deep Ensemble: Acc `0.964` (`[0.936, 0.987]`), Macro-F1 `0.957` (`[0.925, 0.984]`), ECE `0.028` (`[0.014, 0.049]`), AURC `0.0035` (`[0.0004, 0.0103]`), Error AUROC `0.936` (`[0.865, 0.986]`).
  - Deep Ensemble + TS: Acc `0.962` (`[0.931, 0.987]`), Macro-F1 `0.954` (`[0.918, 0.984]`), ECE `0.036` (`[0.022, 0.054]`), AURC `0.0035` (`[0.0004, 0.0101]`), Error AUROC `0.942` (`[0.876, 0.985]`).
- **3. Val-only & Split consistency:** Confirmed `fit_temperature(val_logits, val_labels)` uses `val` only; triage thresholds (`0.25`, `0.65`) are fixed config values in `configs/resnet18_baseline.yaml` (never tuned on `test`); `pids` and `images` in `test_predictions.npz` are 100% identical across all 3 seeds (`42, 123, 2027`).
- **4. DOCX traceability:** All ResNet-18 internal metrics and 5 figures in `ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx` trace to `results_summary.json` / `explainability_summary.json`; remaining `[TBD]` slots (BraTS external test, ResNet-50, EfficientNet-B0) are explicitly marked `[TBD]`.
- **5. Privacy & Git:** Confirmed `armenaslikyan/doubtnet-figshare-processed` is private on Kaggle (`is_private` default, `downloadCount=0`) and `git ls-files` contains zero `.mat`, `.pt`, `.npz`, `.zip`, or raw MRI images.

**Why:** Independent audit of scientific rigor, calibration/triage validity, and data privacy before ASSF 2027 submission.

**Result:** All 5 audit checks passed; `bootstrap_95ci.json` saved.

**Problems:** None.

**AI help:** Antigravity (Gemini Hydrogen (Low)) ran the bootstrap script and completed the 5-point audit.

**Next:**
- Commit `bootstrap_95ci.json` and `LOGBOOK.md` when ready.

## 2026-12-25, Armen (with Antigravity) — Calibration Definition, All-5 Bootstrap CIs, Full-Test Grad-CAM++ & Val-Only Triage

**Done:**
- **1. Single ECE definition:** Explained why `0.0195`/`0.0321` (test point estimates) differed from `0.028`/`0.036` (bootstrap means, due to finite-sample positive bias of ECE). Standardized on `ece_equal` (`15` equal-width bins) point estimate + patient-level bootstrap 95% CI.
- **2. All-5 Bootstrap CIs & Paired Differences (`results/runs/resnet18_baseline/tables/bootstrap_95ci.json`):** Computed 1,000 patient-level bootstrap resamples for Single Softmax, Temperature Scaling, MC Dropout, Deep Ensemble, and Deep Ensemble + TS, plus paired differences vs. Single Softmax.
- **3. Renamed `pointing_game` → `energy_inside_mask` & Full-Test Grad-CAM++ (`460` test slices):**
  - `energy_inside_mask_mean = 0.0422 ± 0.0377` (vs. chance baseline `mask_area_fraction_mean = 0.0163`, **2.59×** above chance).
  - True `pointing_game_hit_rate = 0.2696` (**26.96%** vs. **1.63%** chance baseline, **16.5×** above chance).
- **4. Val-only triage thresholds (`results/runs/resnet18_baseline/tables/val_triage_thresholds.json`):** Selected `auto_threshold = 0.51`, `escalate_threshold = 0.5732` on `val_predictions.npz` only, then evaluated once on `test`: **coverage = 87.61%** (`403/460`), **error rate on kept = 0.74%** (`99.26%` accuracy). **Honesty note:** the test set had already been seen in earlier runs before this threshold selection.
- **5. Updated DOCX:** Regenerated `docs/submission/ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx` with updated metrics and all 5 figures.

**Why:** Resolve ECE reporting consistency, add full paired CIs, measure Grad-CAM++ on all 460 test slices against chance, and select triage thresholds on `val` only.

**Result:** All unit tests (`5/5` targeted, `25/25` full suite), full-test Grad-CAM++, bootstrap CIs, and DOCX export succeeded.

**Problems:** None.

**AI help:** Antigravity (Gemini Hydrogen (Low)) ran the evaluation, bootstrap, and DOCX update.

**Next:**
- Demo via `.venv/bin/streamlit run app/triage_app.py`.

## 2026-12-25, Armen (with Antigravity) — Rewrote ASSF 2027 DOCX Around Actual Study

**Done:**
- Rewrote `docs/submission/ASSF2027_Annex2_2_Project_Outline_hy.md` and regenerated `docs/submission/ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx` around the actual completed study (ResNet-18, 3 seeds, Figshare internal test only, 5 uncertainty methods, val-only triage thresholds, full-test Grad-CAM++, zero `[TBD]` placeholders).
- Placed all results and 5 figures inside the official Results and Discussion sections (no appendix), disclosed AI help, and noted narrowed scope + future work (ResNet-50, EfficientNet-B0, BraTS).

**Why:** Ensure the submission matches only verified results and official ASSF 2027 sections with zero unsupported claims.

**Result:** `ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx` built (`2.2 MB`, `0` `[TBD]` placeholders).

**Problems:** None.

**AI help:** Antigravity (Gemini Hydrogen (Low)) rewrote the report and embedded the figures.

## 2026-12-25, Armen (with Antigravity) — Final Verification, Streamlit Inference Test & Annex 2.1 Research Plan

**Done:**
- Verified Figshare official citation via API (`Cheng, Jun (2017). brain tumor dataset. figshare. Dataset. https://doi.org/10.6084/m9.figshare.1512427.v8`, Version 8 published 2024-12-21).
- Tested `app/triage_app.py` inference pipeline end-to-end on real test image `images/meningioma_107494_100_0002.png` using trained 3-seed ResNet-18 weights (`seed_42`, `seed_123`, `seed_2027` `best.pt`): predicted `meningioma` (`58.9%`), entropy `0.6961`, Grad-CAM++ `(224, 224)`, research-only warning confirmed.
- Drafted `docs/submission/ASSF2027_Annex2_1_Research_Plan_hy.md` and `.docx` (≤3 pages, official headings, honestly noting it was written after ResNet-18 experiments, names/school/supervisor left blank).

**Why:** Complete all pre-submission verification checks and Annex 2.1 draft.

**Result:** All checks passed; LibreOffice is not installed locally so DOCX→PDF page count could not be rendered locally.

**Problems:** None.

**AI help:** Antigravity (Gemini Hydrogen (Low)) ran the verification checks and drafted Annex 2.1.

## 2026-12-26, Armen (with Antigravity) — Cleanup & Launch ResNet-50 + EfficientNet-B0 on Kaggle GPU

**Done:**
- Deleted large local raw/processed dataset folders (`data/raw/figshare/`, `data/processed/`) while keeping `data/subset_10mb/` (9.52 MB), `data/split.csv`, and `data/DATA_LOG.md` (full dataset remains private on Kaggle: `armenaslikyan/doubtnet-figshare-processed`).
- Added `configs/resnet50_main.yaml` and pushed to GitHub (`b081945`).
- Pushed two private Kaggle Tesla T4 GPU kernels (3 seeds each: `42, 123, 2027`):
  - `armenaslikyan/doubtnet-resnet50-main`
  - `armenaslikyan/doubtnet-efficientnet-b0`

**Why:** Free local disk space and run Step 6 (ResNet-50 & EfficientNet-B0 comparisons) unattended on Kaggle GPU overnight.

**Result:** Both kernels queued/running on Kaggle GPU.

**Problems:** None.

**AI help:** Antigravity (Gemini Hydrogen (Low)) cleaned up local data, added `resnet50_main.yaml`, and pushed both Kaggle kernels.

**Next:**
- Check `kaggle kernels status` for both kernels in the morning, download `doubtnet_gpu_artifacts.zip` outputs, and compare against ResNet-18.

## 2026-12-26, Codex — BraTS Kernel Monitor Check

**Done:** Checked `kaggle kernels status armenaslikyan/doubtnet-brats-eval` and its saved logs; corrected the checkpoint and plan to reflect the completed three-backbone runs and current external-evaluation state.

**Result:** Kernel status is `RUNNING`; Kaggle reports no saved log while it is queued or running. No external evaluation artifacts were available to download or analyze.

**Problems:** BraTS recall, leakage results, and generalization gaps remain unknown until the kernel completes.

**Next:** Recheck status; after completion, download and inspect the two requested JSON outputs, then update results and report only verified metrics.

## 2026-12-26, Codex — BraTS Kernel Disk Space Failure

**Done:** Inspected the completed Kaggle logs for `armenaslikyan/doubtnet-brats-eval` and updated CHECKPOINT.md and PLAN.md.

**Result:** The GLI archive downloaded and produced 7,506 slices. The MEN archive downloaded, but extraction stopped with `OSError: [Errno 28] No space left on device` about 27 minutes 49 seconds into the run. The later notebook-output write also failed from the exhausted disk. No external evaluation or leakage JSON was produced.

**Problems:** Current kernel workflow keeps the processed GLI slice output while extracting MEN data, exceeding available Kaggle disk space.

**Next:** Reduce peak disk use in the Kaggle workflow and rerun the frozen evaluation; then retrieve and inspect the JSON outputs.

## 2026-12-26, Codex — Disk-Safe BraTS Evaluation Code

**Done:** Added one-case-at-a-time extraction directly from the archive, omitted unused mask PNGs in the external classification workflow, changed inference to bounded image batches, and vectorized pHash distance comparisons. Prepared a private GPU-enabled Kaggle script and metadata.

**Result:** Python syntax compilation, Kaggle metadata JSON parsing, and `git diff --check` passed. No training or data download was run locally.

**Problems:** The earlier Kaggle failure is addressed in code, but the new version has not yet run. Project approval for BraTS data access is still unconfirmed.

**Next:** Commit and push source, then save the Kaggle version with `--no-run`. Run only after ISEF approval is confirmed.

## 2026-12-26, Codex — Saved Disk-Safe Kaggle Kernel v10

**Done:** Committed and pushed the disk-safe code (`b97d988`), saved private Kaggle kernel version 10 with GPU enabled and `--no-run`, then pulled the saved source back and confirmed it matches the local script.

**Result:** Kaggle has the updated code, and no BraTS download or evaluation was started.

**Problems:** Running the kernel would download BraTS data; ISEF approval confirmation is still missing.

**Next:** Confirm the approval gate, then run v10 and retrieve the evaluation and leakage JSON outputs.

## 2026-12-26, Codex — BraTS v12 Provisional Results and Orientation Concern

**Done:** Inspected the live v12 stream. It prepared 7,506 glioma and 5,939 meningioma slices, reported 0 exact MD5 overlaps and 1 near-pHash overlap, and completed ResNet-18 and ResNet-50 inference. At the latest check, EfficientNet-B0 was at 4,800/13,445 slices. v12 metadata has GPU disabled.

**Provisional pre-fix results:** ResNet-18 accuracy `0.5383`, macro-F1 `0.4827`, glioma recall `0.1886`, meningioma recall `0.9801`, ECE `0.3220`, AURC `0.2969`, error AUROC `0.6811`. ResNet-50 accuracy `0.6695`, macro-F1 `0.6705`, glioma recall `0.5312`, meningioma recall `0.8442`, ECE `0.1732`, AURC `0.2406`, error AUROC `0.6290`. Treat these as provisional because NIfTI orientation has not been checked against Figshare.

**Problems:** v12 is CPU-only and still running. The Kaggle CLI has no stop command; stopping requires the Kaggle UI. MC Dropout and temperature scaling are not implemented in this external evaluator, and per-seed predictions are not saved.

**Next:** Stop v12 in the UI if desired. After ISEF approval confirmation, produce an orientation/mask grid for 5 Figshare and 5 BraTS cases across all three planes, get user review, then decide whether to fix and rerun. Do not use these provisional external results for model selection.

## 2026-12-26, Codex — Saved User-Provided BraTS Pre-Fix Table

**Done:** Saved the complete Kaggle v12 table supplied by the user to `results/tables/brats_pre_fix_results.json` and `.md`; updated CHECKPOINT.md and PLAN.md. Confirmed v12 status is `COMPLETE`.

**Result:** Preserved the displayed metrics for all three backbones at their reported precision, with 13,445 slices, GPU disabled, and orientation explicitly marked unverified. No confidence intervals were added.

**Problems:** Results remain provisional until the NIfTI orientation is checked against Figshare.

**Next:** Confirm ISEF/SRC approval before any new BraTS data access. Prepare the 5+5 visual orientation and mask audit, then pause for user review before changing orientation or rerunning evaluation.

## 2026-12-26, Codex — Archived Kaggle v9 Pre-Fix Failure

**Done:** Retrieved and saved the full Kaggle v9 log to `results/logs/brats_v9_pre_fix_kaggle_logs.json`; saved a failure summary in `results/tables/brats_v9_pre_fix_summary.json` and `.md`.

**Result:** v9 ended `ERROR` after about 28 minutes. It prepared 7,506 GLI slices, then failed during MEN archive extraction with `OSError: [Errno 28] No space left on device`. Model evaluation never started, so v9 has no metrics. The later notebook HTML write also failed from full disk.

**Problems:** The repository contains no BraTS NIfTI/sample images and no Figshare sample images, so a 5+5 orientation/mask grid cannot be produced from available local assets. Downloading new data is gated on ISEF/SRC approval.

**Next:** After approval or user-provided approved samples, make the CPU-only raw-versus-canonical orientation grid and stop for user review before code changes. No training or full evaluation.

## 2026-12-27, Copilot — Shared Agent Skill Move

**Done:** Replaced the `.claude/skills/developing-with-streamlit` and `.agents/skills/developing-with-streamlit` virtualenv symlinks with a portable real directory under `.agents/skills/developing-with-streamlit/`; removed the empty `.claude/` directory.

**Why:** Keep the Streamlit skill available to everyone using the repository without depending on a local `.venv` or a Claude-specific path.

**Result:** `.agents/skills/developing-with-streamlit/SKILL.md` and 96 supporting reference files are present in the repository; `.claude/` no longer exists.

**Problems:** None.

**Next:** Continue with the approved project work. No data, training, or cloud session was used.

## 2026-12-27, Codex — Approval Confirmation and Orientation Audit Preparation

**Done:** Recorded the user's confirmation that all required ISEF/SRC approvals are obtained. Prepared a private CPU-only Kaggle diagnostic kernel to compare current raw NIfTI axes with proposed canonical-RAS views for 5 GLI and 5 MEN cases, with masks and class-matched Figshare samples.

**Why:** Verify orientation visually before changing production preprocessing or interpreting the pre-fix BraTS results.

**Result:** Audit script syntax and Kaggle metadata JSON checks passed. No training and no local dataset download were performed.

**Problems:** None so far; the Kaggle diagnostic has not run yet.

**Next:** Run only the bounded CPU diagnostic; download and inspect its grid, then stop for user review before any code fix or full evaluation.

## 2026-12-27, Codex — Orientation Audit Dependency Failure

**Done:** Started the CPU-only orientation audit kernel v1 and inspected its logs.

**Result:** v1 failed before accessing Figshare or BraTS because Kaggle did not have `synapseclient` installed. No data was downloaded and no image artifact was produced.

**Problems:** The script imported `synapseclient` and `nibabel` before installing them.

**Next:** Install those packages at the top of the audit script and retry; no training or full evaluation.

## 2026-12-27, Codex — Orientation Audit Secret Attachment Failure

**Done:** Retried the audit as Kaggle kernel v2 after adding dependency installation.

**Result:** Dependencies installed, but v2 failed before data access because `SYNAPSE_AUTH_TOKEN` was not attached to the new kernel. No dataset was downloaded.

**Problems:** Kaggle secrets are attached to the established kernel ID; the new audit kernel cannot read that secret.

**Next:** Run the diagnostic script as a CPU-only version of the established kernel ID, which already has the secret; no model training or full evaluation.

## 2026-12-27, Codex — Established-Kernel Secret Failure

**Done:** Pushed and inspected CPU audit kernel v13 under the established `doubtnet-brats-eval` ID; saved its raw logs to `results/logs/brats_orientation_audit_v13_pre_data_access_logs.json`.

**Result:** v13 failed before Synapse login or dataset access because `UserSecretsClient` returned HTTP 400 for `SYNAPSE_AUTH_TOKEN`. No BraTS or Figshare data was downloaded by this attempt.

**Problems:** The secret is unavailable to committed Kaggle runs even under the established kernel ID. The orientation grid was not produced.

**Next:** User must enable the secret for committed kernel runs or provide another approved Synapse access route. Then rerun only the CPU audit, not training or full evaluation.

## 2026-12-27, Codex — Triage App Missing-Sample Fallback

**Done:** Updated `app/triage_app.py` to include only test-split rows whose image files exist. If no prepared images are available locally, the picker uses generated synthetic samples and displays a clear notice; image uploads remain available.

**Why:** The app crashed when `data/split.csv` existed but the corresponding ignored `data/processed/images/` files had been removed.

**Result:** Python syntax compilation and `git diff --check` passed. No training or data access was performed.

**Problems:** None observed. Full Streamlit interaction was not run in this turn.

**Next:** Commit the app fix and state updates; leave unrelated working-tree changes untouched.

## 2026-12-27, Codex — Real Subset Samples and Triage Defaults

**Done:** Changed the sample picker to prefer `data/subset_10mb` real Figshare images and masks, set default entropy thresholds to `0.51` / `0.5732`, added a numeric class-probability table, and clarified that the classifier cannot detect healthy scans.

**Result:** Confirmed 47 subset test rows have existing images and masks. Python syntax compilation passed; no training or data downloads were performed.

**Problems:** None observed. Full Streamlit interaction was not run.

**Next:** Commit the app fix and state updates without staging unrelated working-tree changes.

## 2026-12-27, Codex — Automatic Trained Backbone Selection

**Done:** Mapped each trained backbone to its run directory, removed untrained ConvNeXt-Tiny from the selector, and changed missing checkpoint handling to a friendly error instead of creating an uninitialized model.

**Result:** Confirmed all three mapped run folders contain three `best.pt` checkpoints. Python syntax compilation and `git diff --check` passed; no training was run.

**Problems:** None observed. Full Streamlit interaction was not run.

**Next:** Commit the app/state/docs changes without touching unrelated workspace changes.

## 2026-12-27, Codex — Kaggle v14 BraTS Orientation Audit

**Done:** Pulled the completed Kaggle v14 orientation grid, audit JSON, environment details, and execution log. The grid compares 5 GLI and 5 MEN cases in three planes, with Figshare samples and raw-array vs canonical RAS views. App requirements were checked: backbone-mapped run folders, trained-only selector, friendly missing-weight error, `0.51` / `0.5732` defaults, probability display, and healthy-scan warning.

**Result:** Raw affine axis codes are L/P/S and proposed canonical codes are R/A/S. Preliminary visual verdict: plane identities remain axial/coronal/sagittal; no evidence of a 90-degree plane rotation. Canonical orientation flips the first two axes. No orientation code changed, and no model training/evaluation was run.

**Problems:** None observed in the audit outputs. Visual assessment is limited to the 10 displayed cases.

**Next:** Stop for user review of `results/figures/brats_orientation_audit_v14.png`; wait for approval before changing orientation preprocessing or running external evaluation.

## 2026-12-27, Codex — Corrected BraTS Orientation Preview

**Done:** Updated the Kaggle CPU audit script to pin the same 10 v14 BraTS cases and Figshare references, then apply canonical RAS, `np.rot90(k=1)` to each plane slice and mask, and `np.fliplr` to sagittal slices and masks. Published Kaggle versions 15 and 16 for the requested audit.

**Result:** Both Kaggle versions failed before Synapse access because `UserSecretsClient` received HTTP 400. Saved both failed logs. Created `results/figures/brats_orientation_audit_v14_corrected_preview.png` by applying the specified transforms to the already-rendered v14 canonical panels, preserving image/mask alignment and exact cases. No training, model evaluation, or production preprocessing change.

**Problems:** Raw NIfTI volumes were not reread for the corrected preview; Kaggle secrets service blocked both reruns.

**Next:** Stop for user review of the corrected preview. If raw-volume confirmation is needed, restore Kaggle secret access before rerunning the CPU audit.

## 2026-12-27, Codex — Approved Orientation and Frozen GPU Evaluation

**Done:** Implemented canonical RAS loading and the approved per-slice transform in `src/data/prepare_brats.py`: image and mask both receive `np.rot90(k=1)`, with `np.fliplr` additionally applied to sagittal slices. Updated the GPU Kaggle kernel to verify the exact same 5 GLI + 5 MEN v14 cases directly from NIfTI, fail before inference on any mismatch, then evaluate the three trained backbones across seeds 42/123/2027.

**Evaluation outputs prepared:** Saved per-seed logits and MC logits; use only saved validation temperatures; run the backbone once per batch and repeat the dropout head for 30 MC passes; compute deep-ensemble results and stratified patient-level 95% bootstrap CIs. New outputs use `postfix` names so v9/v12 pre-fix results remain intact.

**Verification:** Python compilation and diff checks passed. Confirmed all nine local checkpoints load with `weights_only=True` plus narrow NumPy safe globals, and mapped saved validation temperatures using the same lexical seed order as the internal report (`seed_123`, `seed_2027`, `seed_42`). No NIfTI volumes were available locally, so the real 10-case verification is an explicit first gate in the Kaggle script. No training/tuning or GPU inference was run.

**Next:** Push the code; user enables `SYNAPSE_AUTH_TOKEN` in Kaggle and clicks Save Version → Save & Run All. Review/stop if the NIfTI gate reports any mismatch.

**Deployment note:** Pushed source to GitHub `main` at `bd31bd1` and published Kaggle kernel v17 (GPU enabled). Kaggle reported v17 queued; the user will enable the secret in the UI and Save Version → Save & Run All. Codex did not start training or model evaluation.

## 2026-12-27, Codex — Allow CPU Fallback in Frozen Runner

**Done:** Removed the Kaggle runner's startup exception when CUDA is unavailable. It now uses CUDA when present and lets the evaluator select CPU otherwise; kernel metadata continues to request GPU.

**Result:** No training or evaluation was run. The user's v17 log showed the runner stopped at the GPU guard before reaching the NIfTI verification gate.

**Next:** Republish the runner and let the user run it.

## 2026-12-27, Codex — Guard Device Logging on CPU

**Done:** Made environment and run-config device logging conditional too; CPU fallback no longer calls CUDA-only `get_device_name()`. Updated the runner description to GPU-preferred.

**Result:** Syntax compilation and diff checks passed. No evaluation was run.

**Next:** Republish the corrected runner; user runs it.

## 2026-12-27, Codex — BraTS Post-Fix Evaluation Results

**Done:** Pulled the completed Kaggle evaluation. Direct NIfTI gate passed for the exact 10 v14 cases (5 GLI, 5 MEN) across all three planes. Evaluation used 13,445 slices from 2,247 patients, three seeds per backbone, saved validation temperatures, 30 head-only MC passes, deep ensemble, and 1,000 stratified patient-bootstrap replicates. Run used CPU; no training/tuning.

**Results:** Deep-ensemble accuracy / macro-F1: ResNet-18 `58.5% / 55.7%`, ResNet-50 `68.6% / 69.1%`, EfficientNet-B0 `61.5% / 65.4%`. ResNet-50 accuracy patient-level 95% CI: `67.0–70.2%`. Ensemble recall (glioma / meningioma): R18 `29.7% / 94.9%`, R50 `62.6% / 76.3%`, EfficientNet `55.5% / 69.0%`. Accuracy gains over rounded v12 pre-fix: +4.7, +1.7, +3.7 points. Results remain below 80%.

**Problems:** Leakage audit found 0 exact MD5 overlaps and 18 pHash pairs at distance ≤4; keep no-leakage claims pending visual review. Meningioma plane counts are nearly balanced (1,983 axial; 1,978 coronal; 1,978 sagittal). Initial NPZ patient IDs were object-typed; local copies were rewritten as Unicode and verified with `allow_pickle=False`, and source export was corrected.

**Saved:** Aggregate metrics, leakage report, orientation grid/gate report, metadata, environment/config, backbone summaries, and all nine per-seed logits/MC-logits files are under `results/`. Bulk slice-PNG download was stopped; PNGs are not needed to preserve evaluation outputs. Kaggle's separate execution-log retrieval hit HTTP 429 rate limiting; environment and run config were downloaded.

**Next:** Review the 18 pHash near matches; keep v9/v12 labeled pre-fix.

## 2026-12-27, Codex — Method Comparisons, pHash Review, and GPU Smoke Preparation

**Verified outputs/logs:** Retrieved the remaining selected Kaggle artifacts and execution log after the first API-rate-limit response. The log confirms the exact NIfTI orientation gate passed, inference completed on CPU in about 12,538 seconds (3 h 29 min), and there was no traceback. Rewrote all nine NPZ files with Unicode patient IDs; every file loads with `allow_pickle=False`. Kept the raw log, per-seed predictions, metadata, and MRI review sheets local.

**Method comparison:** Added the uncalibrated softmax baseline as the mean of three individual-seed metrics (not pooled probabilities), plus 1,000 paired stratified patient-bootstrap comparisons among softmax, temperature scaling, MC Dropout, and deep ensemble. ResNet-50 deep ensemble vs softmax baseline accuracy difference was `+1.12 pp` (paired 95% CI `+0.71` to `+1.58`); ResNet-18 `−0.67 pp` (`−1.05` to `−0.29`); EfficientNet-B0 `+3.52 pp` (`+3.03` to `+3.99`). Full pairwise metric results are in `results/tables/brats_method_comparisons_postfix.json`.

**pHash review:** Visually compared all 18 distance-4 candidates side by side. None appeared to be the same underlying MRI slice; the near hits share general head silhouettes, lesion patterns, and contrast. The conclusion applies to these 18 candidates only. Aggregate review is in `results/tables/brats_phash_visual_review_postfix.json`; review sheets are local under `results/figures/`.

**Smoke test:** Prepared `src/training/resnet50_gpu_smoke.py`, which runs one synthetic-data epoch on CUDA, verifies AMP/optimizer steps and checkpoint reload, and fails before training if CUDA is absent. It was not run; waiting for the user's explicit OK. No DOCX edits.

## 2026-12-27, Codex — Prepare Copilot Attribution Removal

**Found:** The remote GitHub contributors API lists only Armen, but commit `472f530` contains one `Co-authored-by: Copilot` trailer. This is the only Copilot attribution in reachable commit messages.

**Prepared:** In isolated worktree `/tmp/doubtnet-copilot-cleanup`, reworded that commit to remove only the trailer. Verified rewritten `origin/main` has the exact same top-level tree hash (`d911a760…`), zero tracked-file diff, and the same 20 commits in the rewritten range. All changes from that commit remain in the tree. No push performed.

**Next:** `AGENTS.md` requires approval before pushing. Await approval to force-with-lease update `origin/main`; recheck remote SHA first.

## 2026-12-27, Codex — Copilot Attribution Removed from GitHub

**Done:** After the user showed that Copilot still appeared in the repository sidebar, force-with-lease pushed the prepared tree-identical rewrite to `main` (`908bb37`). The single `Co-authored-by: Copilot` trailer was removed from the rewritten `Record BraTS monitoring handoff status` commit (`f5914ac`). GitHub's contributors API now lists only Armen.

**Preservation check:** The remote tree hash was identical before and after the rewrite. Replayed the two local result commits onto the cleaned history and confirmed their final tracked tree matches the prior local tree exactly. Compared `git status --porcelain` before and after; pre-existing uncommitted files remain unchanged.

## 2026-12-27, Codex — Review Colab Pipeline Notebook

**Review:** Antigravity's notebook had valid JSON and code-cell syntax, but its smoke cell imported `src.training.resnet50_gpu_smoke`, which is not present on the public GitHub `main` branch cloned by Colab. Replaced that dependency with inline one-epoch synthetic GPU smoke code using the public `src.models.registry` ResNet-50 implementation.

**Verification:** Notebook JSON and all six code cells parse. Confirmed `SYNAPSE_AUTH_TOKEN` is read only from Colab Secrets, `RUN_FULL_PIPELINE` defaults to `False`, and no DOCX updater is called. Did not rerun pytest or execute GPU code. The guarded full pipeline trains all three configured backbones across three seeds, then evaluates BraTS.

**Next:** User runs Cells 1–4 on Colab GPU and shares Drive space and smoke output. Keep Cells 5–6 disabled until explicit approval; confirm whether the full run should include all three models or only ResNet-50.

## 2026-12-27, Codex — Add Private Drive Token Fallback to Colab Notebook

**Done:** Added a Cell 6 fallback that reads `SYNAPSE_AUTH_TOKEN` from `/content/drive/MyDrive/DoubtNet/.env` when Colab browser Secrets are unavailable to CLI sessions. Colab Secrets remain preferred. The code prints only whether a token was found; it never prints the token. Updated notebook instructions to keep the Drive file private and outside Git.

**Verification:** Notebook JSON and all six code cells parse. No pytest or GPU smoke was run.

## 2026-12-28, Codex — Update Website and README

**Done:** Updated the Armenian/English website and README to show experimental status, current Figshare and BraTS data/method descriptions, Deep Ensemble results, and stated limitations. Verified all displayed values from the per-run Figshare summaries and BraTS external evaluation JSONs.

**Verification:** `git diff --check -- docs/index.html README.md` passed. No tests, staging, commit, or deployment performed.
