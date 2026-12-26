# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 7 (`blocked`): Kaggle v12 is running the disk-safe script with GPU disabled. GLI/MEN prep and leakage scan finished; ResNet-18 and ResNet-50 metrics are available, and EfficientNet is at 4,800/13,445 slices. Treat all v12 metrics as pre-fix/provisional until orientation is verified.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.

## Exact next action
1. Stop v12 from Kaggle UI if continuing is not desired; CLI has no stop command. Do not train or tune on BraTS.
2. Confirm ISEF approval before any new BraTS data access. Then generate a 5+5 Figshare/BraTS orientation-and-mask grid across axial/coronal/sagittal planes for review.
3. After approval of the visual diagnosis, fix orientation and extend external evaluation with per-seed predictions, val-fitted TS, MC Dropout, and patient-level CIs; record current values as pre-fix only.

## Last commit hash
- `b97d988`
