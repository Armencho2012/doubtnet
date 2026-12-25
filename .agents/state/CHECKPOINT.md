# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Hydrogen (XHigh)

## Current step
- Phase 4 complete (`done`). All code, tests, figures, report updater, Streamlit clinical triage app, and Colab/Kaggle GPU runner verified end-to-end on synthetic data. Ready for GPU execution on Colab/Kaggle.

## Done and verified
- Phase 1 pushed (`eae7a51`), Phase 2 pushed (`6b73f87`), Phase 3 pushed (`869dde8`).
- Built Phase 4 modules:
  - `src/uncertainty/evaluate.py`: multi-seed uncertainty comparison + Grad-CAM++ forensics + all 5 300-DPI figures (`reliability_diagram.png`, `risk_coverage_curve.png`, `uncertainty_separation_kde.png`, `gradcam_vs_mask_grid.png`, `confusion_and_triage_matrix.png`).
  - `src/utils/export_report.py`: LaTeX table exporter + safe `update_docx_copy(...)` producing `ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx` with metrics & embedded figures without touching the original.
  - `app/triage_app.py`: Streamlit clinical workstation with live threshold slider, Risk-Coverage dot update, traffic-light decision card (`AUTO-READ` / `STANDARD REVIEW` / `ESCALATE / ABSTAIN`), epistemic/aleatoric decomposition, and Grad-CAM++ + tumor mask overlay.
  - `notebooks/doubtnet_gpu_runner.py` & `notebooks/doubtnet_gpu_runner.ipynb`: Cloud GPU runner packaging weights, logs, metrics, predictions, configs, figures, and updated `.docx` into `doubtnet_gpu_artifacts.zip`.
  - `tests/test_end_to_end_smoke.py`: Full end-to-end synthetic smoke test (`data -> split -> 2-seed train -> eval -> 5 plots -> docx copy -> compile checks`).
- Verification:
  - `.venv/bin/python -m pytest -v` → **`24 passed in 33.47s`**.
  - Zero real data downloaded and zero real training run on local laptop.

## In progress
- None (awaiting cloud GPU run by user).

## Exact next action
1. User opens `notebooks/doubtnet_gpu_runner.ipynb` on **Google Colab** or **Kaggle** (GPU enabled) when ready to run real Figshare 3-seed training (note ASSF 2027 vs. ISEF date rule in `LOGBOOK.md` / `PLAN.md`).
2. Download `doubtnet_gpu_artifacts.zip`, extract into `results/runs/`, and launch `.venv/bin/streamlit run app/triage_app.py`.
3. When BraTS access via Synapse is ready, add `src/data/prepare_brats.py` and cross-dataset `imagehash` check (Steps 3–4 & 7–8).

## Plan of the previous agent and why
- Completed all 4 architecture phases cleanly with checkpoints and GitHub pushes after every phase, preserving `README.md` folder layout and local CPU-only guard.

## Failed attempts (do not repeat)
- Never use `--index-strategy unsafe-best-match` (use two-step PyPI + `--no-deps` PyTorch CPU index).
- NumPy 2.5 removed `np.trapz` (use `np.trapezoid`).
- Do not unpack `**val_payload, **val_mc` into `np.savez_compressed` (overlapping keys).

## Open questions for the humans
- Run `notebooks/doubtnet_gpu_runner.ipynb` on **Google Colab** or **Kaggle** GPU next?
- Confirm ISEF/SRC form status if advancing beyond ASSF 2027.

## Last commit hash
- Base before Phase 4 commit: `869dde8`
