# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Helium (Low)

## Current step
- Step 6 (`done`): Pulled full artifacts for `resnet50_main` & `efficientnet_b0`, verified all 9 `best.pt` weights load, and computed paired patient-level bootstrap 95% CIs (`results/tables/backbone_paired_bootstrap_95ci.json`).

## Done and verified
- All 3×3 `best.pt` weights load; `test` split (`34` patients, `460` slices) identical across all 3 backbones × 3 seeds.
- `resnet50 - resnet18`: all 95% CIs cross 0 (Acc `+0.0043`, ECE `-0.0045`, AURC `-0.0011`, Error AUROC `+0.0171`).
- `efficientnet_b0 - resnet18`: Error AUROC `-0.0679 [-0.1246, -0.0077]` (sig. worse).
- `resnet50 - efficientnet_b0`: AURC `-0.0036 [-0.0097, -0.0002]` & Error AUROC `+0.0851 [+0.0188, +0.1568]` (sig. better).
- Phase 1 DOCX untouched; no BraTS yet.

## Exact next action
- Push `src/data/prepare_brats.py` & `results/tables/backbone_paired_bootstrap_95ci.json`, then run BraTS GLI/MEN extraction on Kaggle using `SYNAPSE_AUTH_TOKEN` secret.

## Last commit hash
- `b28e967`
