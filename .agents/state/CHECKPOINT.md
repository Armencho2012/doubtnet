# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 7 (`blocked`): Disk-safe evaluation code is prepared. Save it to Kaggle without running; actual BraTS download/evaluation remains gated on ISEF approval confirmation.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.

## Exact next action
1. Commit and push the streaming extractor, bounded-memory inference, and updated private Kaggle kernel source; save the Kaggle version with `--no-run`.
2. Wait for confirmation that the project has ISEF approval for BraTS access before any run that downloads BraTS data.
3. After an approved run completes, download and verify both JSON outputs and report external results without tuning.

## Last commit hash
- `edeb4a9` (repository HEAD before this handoff update)
