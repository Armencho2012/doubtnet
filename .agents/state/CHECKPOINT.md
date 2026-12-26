# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 7 (`blocked`): Disk-safe evaluation is saved as Kaggle kernel version 10 with GPU enabled, and the saved source was pulled back and matched locally. Actual BraTS download/evaluation remains gated on ISEF approval confirmation.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.

## Exact next action
1. Confirm ISEF approval for BraTS data access before starting kernel version 10.
2. After an approved run completes, download and verify both JSON outputs.
3. Compare external recalls with internal results without using BraTS outcomes to tune models or thresholds.

## Last commit hash
- `b97d988`
