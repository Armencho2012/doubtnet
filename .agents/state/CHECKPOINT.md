# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- Step 3/7 (`doing`): User confirmed approvals on 2026-12-27. The CPU-only orientation audit script is prepared and syntax-checked; it compares current raw axes with proposed canonical-RAS orientation for 5 GLI + 5 MEN cases, beside Figshare image/mask samples. No training or production code change.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Commit the approval record, v9 pre-fix archive, and dedicated orientation-audit script/metadata; do not stage unrelated skill or results changes.
2. Run only the CPU Kaggle diagnostic with a bounded timeout, then download and inspect the image grid, orientation metadata, environment, and logs.
3. Stop and show the grid for user review before changing production orientation code. No training or full evaluation.

## Last commit hash
- `2cf2146`
