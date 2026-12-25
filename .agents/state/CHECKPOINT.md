# Checkpoint

## Last updated
- Date: 2026-12-26
- Agent / model: Antigravity / Gemini Hydrogen (Low)

## Current step
- Step 6 (`doing`): `armenaslikyan/doubtnet-resnet50-main` and `armenaslikyan/doubtnet-efficientnet-b0` launched on Kaggle Tesla T4 GPU (3 seeds each). Local `data/raw/figshare/` and `data/processed/` deleted; `data/subset_10mb/` kept.

## Done and verified
- ResNet-18 3-seed baseline complete & audited (`43b76ac` / `b59d9fa`).
- `configs/resnet50_main.yaml` added and pushed (`b081945`).
- Deleted `data/raw/figshare/` and `data/processed/` locally; kept `data/subset_10mb/`, `data/split.csv`, `data/DATA_LOG.md`.
- Pushed `armenaslikyan/doubtnet-resnet50-main` and `armenaslikyan/doubtnet-efficientnet-b0` to Kaggle GPU.

## Exact next action
1. Check `kaggle kernels status armenaslikyan/doubtnet-resnet50-main` and `kaggle kernels status armenaslikyan/doubtnet-efficientnet-b0` until both are `COMPLETE`.
2. Download `doubtnet_gpu_artifacts.zip` from each into `results/runs/resnet50_main/` and `results/runs/efficientnet_b0/`.
3. Compare ResNet-18 vs. ResNet-50 vs. EfficientNet-B0.

## Last commit hash
- `b081945`
