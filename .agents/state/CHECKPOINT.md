# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- BraTS orientation audit v14 (`awaiting user review`): Pulled 5 GLI + 5 MEN cases across axial, coronal, and sagittal planes, with Figshare comparisons and raw vs canonical RAS views. Preliminary visual verdict: no evidence of a 90-degree plane rotation; RAS flips the first two axes. No orientation code changed and no model training/evaluation ran.
- App (`done`): Backbone selects its trained run folder; ConvNeXt-Tiny is hidden; missing weights show a friendly error; thresholds default to `0.51` / `0.5732`; class probabilities display; healthy/no-tumor limitation is warned.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. User reviews `results/figures/brats_orientation_audit_v14.png` and approves or rejects the proposed RAS orientation change.
2. Do not change orientation preprocessing or run external evaluation until user approval.
3. No training.

## Last commit hash
- `d7893f9`
