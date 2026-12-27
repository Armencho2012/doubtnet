# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- Step 3/7 (`blocked`): Kaggle audit v13 on the established kernel ID also failed before data access because the committed run cannot access `SYNAPSE_AUTH_TOKEN`. Raw failure log is saved at `results/logs/brats_orientation_audit_v13_pre_data_access_logs.json`. No training or data download occurred.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Attach/enable the `SYNAPSE_AUTH_TOKEN` Kaggle secret for committed runs of `doubtnet-brats-eval`, or provide another approved way to access the Synapse archives.
2. Retry only the CPU 5+5 orientation diagnostic; download and inspect the grid, metadata, environment, and logs. No training or full evaluation.
3. Stop and show the grid for user review before changing production orientation code.

## Last commit hash
- `d119b71`
