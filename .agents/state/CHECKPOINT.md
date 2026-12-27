# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- BraTS orientation audit (`awaiting user review`): The requested canonical RAS + per-slice `np.rot90(k=1)` + sagittal `np.fliplr` preview is saved for the same v14 cases. Kaggle v15/v16 failed before Synapse access because the Kaggle secrets service returned HTTP 400; the preview was transformed from saved v14 rendered panels. No training/model evaluation and no production orientation change.
- App (`done`): Backbone selects its trained run folder; ConvNeXt-Tiny is hidden; missing weights show a friendly error; thresholds default to `0.51` / `0.5732`; class probabilities display; healthy/no-tumor limitation is warned.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. User reviews `results/figures/brats_orientation_audit_v14_corrected_preview.png` and approves or requests another orientation adjustment.
2. If raw-volume verification is needed, restore Kaggle Synapse secret access before rerunning the CPU audit.
3. Do not change production preprocessing or run model evaluation without approval.

## Last commit hash
- `f81da11`
