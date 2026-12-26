# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 3/7 (`doing`): BraTS 2023 GLI/MEN discovery kernel (`armenaslikyan/doubtnet-brats-eval`) pushed on Kaggle CPU to inspect `syn64952532` archive structure & disk space before downloading.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.

## Exact next action
1. Check `kaggle kernels status armenaslikyan/doubtnet-brats-eval` and read logs to see `syn64952532` (BraTS-GLI / BraTS-MEN) file layout.
2. Push full BraTS GLI then MEN extraction + `imagehash` leakage check + frozen `eval_brats.py` on Kaggle GPU.
3. Download `brats_external_eval.json` and `brats_figshare_leakage.json` locally.

## Last commit hash
- `94019b8`
