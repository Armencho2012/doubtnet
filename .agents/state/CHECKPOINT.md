# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- App fix (`done`): The backbone selector maps ResNet-18, ResNet-50, and EfficientNet-B0 to their trained run folders; ConvNeXt-Tiny is hidden. Missing weights stop the app with a helpful message instead of using random weights. No training.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Record the trained-only selector and missing-checkpoint behavior in PLAN.md and LOGBOOK.md.
2. Commit only app/state/docs changes; preserve unrelated working-tree changes.
3. No training.

## Last commit hash
- `7c0e4c3`
