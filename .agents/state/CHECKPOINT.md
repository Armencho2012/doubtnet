# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Hydrogen (XHigh)

## Current step
- Phase 2 complete (`done`), moving immediately to Phase 3 (Uncertainty metrics, Temperature Scaling, Deep Ensemble aggregation, Grad-CAM++, publication-grade 300-DPI figures).

## Done and verified
- Phase 1 pushed at `eae7a51`.
- Built `src/models/registry.py` (ResNet-18/50, EfficientNet-B0, ConvNeXt-Tiny with configurable MC Dropout heads and `enable_mc_dropout` keeping BatchNorm/LayerNorm in `eval`).
- Built `src/training/train.py` (mixed precision `torch.amp.autocast('cuda')` + CPU fallback, resumable `last.pt` & `best.pt` with full RNG states, `env_info.json` with `python --version` + `pip freeze`, val-only checkpoint selection, MC Dropout logits export, CPU guard blocking accidental real training on laptop).
- Added `tests/test_models_and_training.py`.
  - Verification: `.venv/bin/python -m pytest -v` → `19 passed in 17.43s`.

## In progress
- Phase 3:
  - `src/uncertainty/metrics.py` (Top-1 Acc, Macro-F1, Per-class AUROC, Brier, NLL, equal-width & adaptive ECE, AURC, E-AURC, 3-tier clinical triage, Predictive/Expected Entropy + Mutual Information decomposition).
  - `src/uncertainty/calibrate.py` (Temperature Scaling optimizing NLL on `val` only + Deep Ensemble + Temperature Scaling aggregation across seeds).
  - `src/explain/gradcam.py` (Grad-CAM++, Energy-Based Pointing Game & CAM-vs-Mask IoU, Top-K failure & high-uncertainty gallery).
  - `src/utils/viz.py` (5 publication-grade 300-DPI Okabe-Ito/Viridis plots).

## Exact next action
1. Implement Phase 3 modules (`src/uncertainty/`, `src/explain/`, `src/utils/viz.py`) and `tests/test_uncertainty_and_explain.py`.
2. Run `.venv/bin/python -m pytest -v`.
3. Update `CHECKPOINT.md` and `LOGBOOK.md`, commit, and push Phase 3 to GitHub.

## Plan of the previous agent and why
- Systematic 4-phase build with commit + GitHub push after every phase and zero real training on local CPU laptop.

## Failed attempts (do not repeat)
- Never pass overlapping keys (`**val_payload, **val_mc`) to `np.savez_compressed`; unpack explicitly.

## Open questions for the humans
- Confirm cloud runtime (`Google Colab` vs `Kaggle`) when ready for GPU execution.

## Last commit hash
- Base before Phase 2 commit: `eae7a51`
