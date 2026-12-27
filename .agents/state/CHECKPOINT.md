# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- Step 3/7 (`doing`): Audit v2 installed dependencies but failed before data access because the new kernel cannot access the existing Synapse secret. Reuse the established kernel ID, which already has the secret, for the CPU-only diagnostic. No training or production orientation change.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Point the audit metadata at the existing `doubtnet-brats-eval` kernel ID so its attached secret is available; syntax-check metadata.
2. Run only the CPU diagnostic, then download and inspect its grid, metadata, environment, and logs. No training or full evaluation.
3. Stop and show the grid for user review before changing production orientation code.

## Last commit hash
- `2cf2146`
