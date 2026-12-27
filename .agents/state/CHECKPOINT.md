# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- BraTS post-fix analysis (`complete; smoke test awaiting approval`): verified Kaggle outputs and log (CPU, 12,538 sec, no traceback); NIfTI gate passed; 13,445 slices / 2,247 patients, 3 seeds/backbone, saved T, 30 head-only MC passes. Added uncalibrated softmax baseline and paired 1,000-draw patient CIs across all method pairs. All 18 pHash candidates were visually reviewed; none appeared to be the same underlying slice. Prepared a synthetic-data, one-epoch ResNet-50 GPU smoke script; it has not been run and requires CUDA.
- App (`done`): Backbone selects its trained run folder; ConvNeXt-Tiny is hidden; missing weights show a friendly error; thresholds default to `0.51` / `0.5732`; class probabilities display; healthy/no-tumor limitation is warned.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Wait for user approval before running the synthetic one-epoch ResNet-50 GPU smoke test.
2. Keep the smoke test separate from real-data training and keep model results frozen.
3. No DOCX changes until requested.

## Last commit hash
- `084a382`
