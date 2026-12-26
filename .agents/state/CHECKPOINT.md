# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 7/8 (`doing`): Monitor the already-submitted BraTS external evaluation kernel. Live status checked 2026-12-26: `RUNNING`; no external JSON artifacts are available yet.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.

## Exact next action
1. Recheck Kaggle status; when `COMPLETE`, download only the two requested JSON evaluation artifacts and verify their contents.
2. Compare external recall with the three Figshare backbones and summarize imagehash leakage evidence without using external results to tune models or thresholds.
3. Update PLAN.md and LOGBOOK.md with verified outcomes; preserve all existing uncommitted files and stage only the intended state/results changes.

## Last commit hash
- `edeb4a9` (repository HEAD before this handoff update)
