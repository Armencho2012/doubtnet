# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Hydrogen (XHigh)

## Current step
- Phase 1 complete (`done`). Next: Phase 2 (Model registry + resumable multi-seed trainer + tests).

## Done and verified
- Installed `torchvision==0.29.2+cpu`, `pyyaml==6.0.5`, `h5py==3.16.0`, `pillow==13.0.0`, `matplotlib==3.11.2`, `imagehash==5.0.3`, `streamlit==1.69.0` safely via two-step CPU install; updated `requirements.txt`, `requirements-cpu.txt`, `requirements-gpu.txt`, `.gitignore`.
  - Verification: `uv pip check --python .venv/bin/python` → `Checked 61 packages in 1ms / All installed packages are compatible`.
- Added YAML experiment configs: `configs/smoke_test.yaml`, `configs/resnet18_baseline.yaml`, `configs/efficientnet_b0.yaml`.
- Built Data Engine:
  - `src/data/preprocess.py`: 1st–99th percentile clipping, z-score normalization, aspect-preserving letterbox padding (+ mask alignment), MD5 + perceptual pHash hashing.
  - `src/data/prepare_figshare.py`: MATLAB v7 (`scipy.io`) + v7.3 HDF5 (`h5py`) `.mat` reader, cross-patient duplicate audit, `data_audit.json`, synthetic MRI generator (`--synthetic`), optional Figshare API downloader (`--download`, not run).
  - `src/data/make_split.py`: added `StratifiedGroupKFold` (`method="stratified_group"`) preserving both patient isolation and class balance alongside `group_shuffle`.
  - `src/data/dataset.py`: `BrainTumorDataset` (train-only augmentation, aligned masks) and `compute_class_weights`.
- Added `tests/test_data.py`.
  - Verification: `.venv/bin/python -m pytest -v` → `12 passed in 5.52s`.

## In progress
- Phase 2: Model registry (`src/models/registry.py`) and resumable mixed-precision multi-seed trainer (`src/training/train.py`).

## Exact next action
1. Update `CHECKPOINT.md` before starting Phase 2 edits.
2. Build `src/models/registry.py` (ResNet-18, ResNet-50, EfficientNet-B0, ConvNeXt-Tiny with configurable MC Dropout heads and `enable_mc_dropout` keeping BatchNorm in `eval`).
3. Build `src/training/train.py` (mixed precision `torch.amp.autocast('cuda')` + CPU fallback, resumable `last.pt` & `best.pt` with model/optimizer/scheduler/epoch/RNG states, `python --version` & `pip freeze` logging, multi-seed support, `--smoke-test` mode).
4. Add `tests/test_models_and_training.py`, run `pytest -v`, update state, commit & push.

## Plan of the previous agent and why
- Systematic 4-phase build of publication-grade DoubtNet pipeline with zero real training on local CPU laptop and commit + GitHub push after every phase.

## Failed attempts (do not repeat)
- Never use `--index-strategy unsafe-best-match`; always install PyPI deps from `requirements.txt` first, then `torch` + `torchvision` from PyTorch CPU index with `--no-deps`.

## Open questions for the humans
- Confirm cloud runtime (`Google Colab` vs `Kaggle`) when ready to execute the GPU runner on real Figshare data.

## Last commit hash
- Base before Phase 1 commit: `1591166` (`Expand Annex 2.2 project report to full ~15-page structure with Word tables`)
