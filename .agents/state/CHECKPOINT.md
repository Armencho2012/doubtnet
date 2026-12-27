# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Codex

## Current step
- GitHub attribution cleanup (`done`): removed the only `Co-authored-by: Copilot` trailer from the remote history with a force-with-lease update. Remote `main` is `908bb37`; GitHub's contributors API now lists only Armen. Rewrote the local result commits onto the cleaned history and verified the committed tree is identical; the workspace's pre-existing uncommitted status is unchanged.
- App (`done`): Backbone selects its trained run folder; ConvNeXt-Tiny is hidden; missing weights show a friendly error; thresholds default to `0.51` / `0.5732`; class probabilities display; healthy/no-tumor limitation is warned.

## Done and verified
- Step 6 (`done`): `resnet18_baseline`, `resnet50_main`, `efficientnet_b0` trained (3 seeds each) on Kaggle GPU; all 9 `best.pt` weights verified locally; paired backbone bootstrap CIs in `results/tables/backbone_paired_bootstrap_95ci.json`.
- `src/data/prepare_brats.py` + `tests/test_prepare_brats.py` (1 passed) + `src/uncertainty/eval_brats.py` pushed (`94019b8`).
- `armenaslikyan/doubtnet-brats-eval` pushed on CPU with `SYNAPSE_AUTH_TOKEN` secret.
- `.agents/skills/developing-with-streamlit/` moved to a portable repository copy (recorded by Copilot).

## Exact next action
1. ResNet-50 synthetic GPU smoke test remains unrun pending user approval.
2. Preserve remaining uncommitted workspace changes; do not push the two local result commits unless requested.
3. No DOCX edits until requested.

## Last commit hash
- `2d2481d`
