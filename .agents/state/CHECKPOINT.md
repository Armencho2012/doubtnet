# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Kaggle 3-seed ResNet-18 baseline (`armenaslikyan/doubtnet-resnet18-baseline` v4) **COMPLETE** and downloaded locally into `results/runs/resnet18_baseline/`.

## Done and verified
- Kaggle Tesla T4 GPU run (`armenaslikyan/doubtnet-resnet18-baseline` v4) finished cleanly (`KernelWorkerStatus.COMPLETE`).
- Downloaded and extracted `doubtnet_gpu_artifacts.zip` (711 MB: `seed_42`, `seed_123`, `seed_2027` checkpoints + predictions + `env_info.json`, 5 300-DPI figures, `results_summary.json`, `results_table.md`, `results_table.tex`, `explainability_summary.json`, `ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx`).
- Real 3-seed Figshare internal test results:
  - Single Softmax: Acc `0.9500 ± 0.0175`, Macro-F1 `0.9420 ± 0.0204`, ECE `0.0317 ± 0.0079`, AURC `0.0048 ± 0.0019`, Error AUROC `0.9375 ± 0.0084`
  - Temperature Scaling: ECE `0.0247 ± 0.0055`
  - MC Dropout: Macro-F1 `0.9422 ± 0.0203`, ECE `0.0314 ± 0.0094`, Error AUROC `0.9371 ± 0.0081`
  - Deep Ensemble: Acc `0.9652`, Macro-F1 `0.9604`, ECE `0.0195`, AURC `0.0031`, Error AUROC `0.9360`
  - Deep Ensemble + TS: Acc `0.9630`, Macro-F1 `0.9580`, ECE `0.0321`, AURC `0.0031`, Error AUROC `0.9409`
- Copied `ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx` (2.2 MB, ≤ 8 MB) to `docs/submission/`.

## In progress
- None.

## Exact next action
1. Launch Streamlit demo locally: `.venv/bin/streamlit run app/triage_app.py` (point Run directory to `results/runs/resnet18_baseline`).
2. Review `docs/submission/ASSF2027_Annex2_2_Project_Outline_hy_UPDATED.docx` in Word/LibreOffice before ASSF 2027 submission.
3. Next research steps: ResNet-50 / EfficientNet-B0 on Kaggle GPU, and BraTS external test once Synapse access is approved.

## Plan of the previous agent and why
- Completed 3-seed GPU training on Kaggle, downloaded and verified all artifacts locally, and updated `PLAN.md`, `LOGBOOK.md`, and `docs/submission/`.

## Failed attempts (do not repeat)
- Kaggle v1 failed on GPU RNG state tensor device (`cuda:0` vs `cpu`) — fixed in `8270150`.
- Kaggle v3 failed because Kaggle auto-extracts dataset `.zip`s — fixed in `run_doubtnet.py` v4.

## Open questions for the humans
- Ready to launch `streamlit run app/triage_app.py` or run `ResNet-50` / `EfficientNet-B0` next?

## Last commit hash
- Base before this commit: `8270150`
