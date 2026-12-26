# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 7 (`blocked`): Kaggle BraTS external-evaluation run failed during MEN extraction with `OSError: [Errno 28] No space left on device` after GLI preparation completed.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.

## Exact next action
1. Make the BraTS kernel fit Kaggle disk limits (avoid extracting both full cohorts alongside accumulated PNG slices), then rerun the frozen evaluation on Kaggle.
2. When `COMPLETE`, download and verify `brats_external_eval.json` and `brats_figshare_leakage.json`.
3. Compare external recall with the three Figshare backbones; do not tune models or thresholds on external results. Preserve unrelated working-tree changes.

## Last commit hash
- `edeb4a9` (repository HEAD before this handoff update)
