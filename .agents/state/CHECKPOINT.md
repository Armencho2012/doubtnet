# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- Frozen evaluation runner (`ready to repush`): Kaggle metadata already requests GPU. Removed the hard GPU requirement so inference prefers CUDA and falls back to CPU if Kaggle starts without GPU. No training/tuning.
- App (`done`): Backbone selects its trained run folder; ConvNeXt-Tiny is hidden; missing weights show a friendly error; thresholds default to `0.51` / `0.5732`; class probabilities display; healthy/no-tumor limitation is warned.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Publish the runner change to GitHub/Kaggle; user will run it.
2. Confirm the 10-case NIfTI gate passes before reviewing any post-fix inference outputs.
3. Keep all v9/v12 pre-fix results intact; no training/tuning.

## Last commit hash
- `bd31bd1`
