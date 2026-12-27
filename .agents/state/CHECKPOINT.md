# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- Approved orientation and frozen evaluation code (`ready for user Kaggle run`): `prepare_brats.py` now canonicalizes NIfTI pairs to RAS, rotates every image/mask slice with `np.rot90(k=1)`, and applies sagittal `np.fliplr`. The Kaggle GPU script verifies the exact v14 5+5 NIfTI cases and stops before inference on any mismatch; if they pass, it runs three trained backbones × three seeds, saved validation T, head-only MC Dropout, ensemble, per-seed logits, and patient-level CIs. No training/tuning.
- App (`done`): Backbone selects its trained run folder; ConvNeXt-Tiny is hidden; missing weights show a friendly error; thresholds default to `0.51` / `0.5732`; class probabilities display; healthy/no-tumor limitation is warned.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. Push the prepared source and Kaggle kernel code; user will enable `SYNAPSE_AUTH_TOKEN` in the Kaggle UI and Save & Run All.
2. Confirm the 10-case NIfTI gate passes before reviewing any post-fix inference outputs.
3. Keep all v9/v12 pre-fix results intact; no training/tuning.

## Last commit hash
- `3a380a9`
