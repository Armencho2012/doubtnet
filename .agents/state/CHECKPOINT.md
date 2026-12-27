# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Antigravity (Gemini Helium)

## Current step
- **Colab migration (`ready for user smoke run; full pipeline gated`)**: Antigravity created `notebooks/doubtnet_colab_pipeline.ipynb` (13 cells). Cell 4 now runs the one-epoch synthetic ResNet-50 GPU test inline through the public repo's `src.models.registry`; it no longer depends on the unpushed local smoke helper. Notebook JSON and all code-cell AST syntax pass. No pytest or GPU run was performed in this review.
  - Cell 1 mounts Drive and checks free space first (`MIN_DRIVE_FREE_GB = 15.0`).
  - Cell 2 clones/pulls repo, installs deps, checks GPU, saves Python/Torch/CUDA/`pip freeze` to Drive.
  - Cell 3 reads `SYNAPSE_AUTH_TOKEN` strictly from `google.colab.userdata` (never hardcoded/printed).
  - Cell 4 runs `pytest -v` + inline 1-epoch synthetic ResNet-50 AMP/checkpoint smoke to Drive, then stops (`RUN_FULL_PIPELINE = False`).
  - Cells 5–6 (guarded) train all three configured backbones × 3 seeds, then run frozen BraTS eval with the exact 10-case NIfTI orientation gate and existing preprocessing. No DOCX code is called.
- GitHub Copilot attribution cleanup (`done`): remote `main` is `908bb37`; the only co-author trailer was removed with identical tracked tree. GitHub's contributors API lists only Armen. Local commits and uncommitted files are preserved.

## Done and verified
- Created `notebooks/doubtnet_colab_pipeline.ipynb`; JSON and `ast.parse` passed for all code cells.
- Local `.venv/bin/python -m pytest -q`: `26 passed in 34.29s`.
- Installed `google-colab-cli==0.8.1` via `uv tool install google-colab-cli` (`colab` on PATH). Not logged in yet (`~/.config/colab*` and `~/.colab*` absent).
- Step 6 (`done`): 3 backbones × 3 seeds trained on Kaggle GPU; 9 `best.pt` weights verified locally.
- Step 7 (`done` CPU post-fix): BraTS eval completed (13,445 slices / 2,247 patients).

## Exact next action
1. User runs notebook Cells 1–4 on Colab GPU and shares Drive-space and smoke results.
2. Wait for user approval before enabling `RUN_FULL_PIPELINE = True`.
3. Confirm whether the full run should train all three backbones or only ResNet-50; do not edit DOCX files.

## Last commit hash
- `d526d86`
