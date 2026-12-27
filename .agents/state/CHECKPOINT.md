# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- App fix (`done`): The triage app filters split rows to files that exist and clearly reports when its sample picker uses synthetic demo images; uploaded images remain available.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Record the missing-local-data fallback fix in PLAN.md and LOGBOOK.md.
2. Commit only app/state/docs changes; preserve unrelated working-tree changes.
3. Keep training and data access out of this app fix.

## Last commit hash
- `0307818`
