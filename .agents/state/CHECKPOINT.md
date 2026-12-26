# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 7 (`blocked`): Kaggle v9 failure logs and summary are saved as pre-fix. No BraTS NIfTI or Figshare sample images are present locally, so the requested orientation grid cannot be generated without approved data access.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.

## Exact next action
1. Confirm ISEF/SRC approval for BraTS data access, or have the user provide approved local sample files; no dataset downloads until then.
2. Generate a CPU-only 5-GLI + 5-MEN, three-plane image/mask comparison beside Figshare, with raw and proposed canonical orientation side by side.
3. Stop for the user's review before changing the production orientation code. No training or full evaluation.

## Last commit hash
- `9c1abb6`
