# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Hydrogen (XHigh)

## Current step
- Phase 3 complete (`done`). Next: Phase 4 (Evaluation & Failure Gallery pipeline, Streamlit Clinical Triage App, Report & Safe `.docx` Updater, Colab/Kaggle GPU runner, and end-to-end `--smoke-test`).

## Done and verified
- Phase 1 pushed (`eae7a51`), Phase 2 pushed (`6b73f87`).
- Built Phase 3 modules:
  - `src/uncertainty/metrics.py`: Top-1 Acc, Macro-F1, Per-class & Macro AUROC, Brier, NLL, equal-width & adaptive ECE, AURC, E-AURC, Error-Detection AUROC, 3-tier Clinical Triage simulation, and Predictive/Expected Entropy + Mutual Information decomposition.
  - `src/uncertainty/calibrate.py`: Val-only Temperature Scaling (`L-BFGS-B`), multi-seed comparison (Softmax vs TS vs MC Dropout vs Deep Ensemble vs Deep Ensemble + TS), JSON/Markdown benchmark exporter.
  - `src/explain/gradcam.py`: Grad-CAM++, Energy-Based Pointing Game, CAM-vs-Mask IoU, and tumor mask deletion confidence drop check.
  - `src/utils/viz.py`: 5 publication-grade 300-DPI Okabe-Ito plots (`reliability_diagram`, `risk_coverage_curve`, `uncertainty_separation_kde`, `gradcam_vs_mask_grid`, `confusion_and_triage_matrix`).
- Added `tests/test_uncertainty_and_explain.py`.
  - Verification: `.venv/bin/python -m pytest -v` → `22 passed in 19.20s`.

## In progress
- Phase 4:
  1. `src/uncertainty/evaluate.py` — full multi-seed evaluation, failure/uncertainty gallery + all 5 figures.
  2. `src/utils/export_report.py` — updates a **copy** (`ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx`) safely with real metrics & figures (never overwrites original).
  3. `app/triage_app.py` — Streamlit clinical triage workstation with live threshold slider, traffic-light decision card, epistemic/aleatoric gauges, and Grad-CAM++/mask overlay.
  4. `notebooks/doubtnet_gpu_runner.py` & `notebooks/doubtnet_gpu_runner.ipynb` — self-contained Colab/Kaggle GPU launcher zipping all artifacts cleanly.
  5. End-to-end `--smoke-test` pipeline verification + final `pytest -v` + push to GitHub.

## Exact next action
- Implement Phase 4 files, run full `pytest` and `--smoke-test`, update `CHECKPOINT.md`, `PLAN.md`, `LOGBOOK.md`, `README.md`, commit, and push to GitHub.

## Plan of the previous agent and why
- Systematic 4-phase build with checkpoints and GitHub push after each phase and zero real training on local CPU laptop.

## Failed attempts (do not repeat)
- NumPy 2.5 removed `np.trapz`; always use `np.trapezoid`.

## Open questions for the humans
- Choose `Google Colab` or `Kaggle` to run `notebooks/doubtnet_gpu_runner.ipynb` on real Figshare data when ready.

## Last commit hash
- Base before Phase 3 commit: `6b73f87`
