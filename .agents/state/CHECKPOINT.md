# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 7 (`blocked`): Kaggle v12 completed with GPU disabled. The user supplied the complete 3-backbone summary; it is being saved as pre-fix/provisional because NIfTI orientation remains unverified.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.

## Exact next action
1. Save the provided v12 metric table as a pre-fix artifact and update PLAN.md / LOGBOOK.md.
2. Confirm ISEF approval before any new BraTS data access. Then generate a 5+5 Figshare/BraTS orientation-and-mask grid across axial/coronal/sagittal planes for review.
3. Only after review approval, fix orientation and extend evaluation with per-seed predictions, val-fitted TS, MC Dropout, and patient-level CIs; never tune on the external test.

## Last commit hash
- `0c25dbb`
