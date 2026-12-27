# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- BraTS post-fix evaluation (`complete; pHash review pending`): Kaggle completed on CPU. Exact 5 GLI + 5 MEN NIfTI gate passed across all three planes. 13,445 slices / 2,247 patients evaluated with 3 seeds per backbone, saved validation T, 30 head-only MC passes, ensemble, and patient-bootstrap CIs. No training/tuning. pHash found 0 exact and 18 distance-≤4 near matches.
- App (`done`): Backbone selects its trained run folder; ConvNeXt-Tiny is hidden; missing weights show a friendly error; thresholds default to `0.51` / `0.5732`; class probabilities display; healthy/no-tumor limitation is warned.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Review the 18 pHash near matches before making a final no-leakage claim.
2. Record post-fix metrics and compare them with v12 pre-fix results.
3. Keep v9/v12 outputs labeled pre-fix; no training/tuning.

## Last commit hash
- `33d44a4`
