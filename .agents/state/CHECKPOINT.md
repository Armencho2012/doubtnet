# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Hydrogen (XHigh)

## Current step
- Ready for Option A (user browser download of Figshare `.zip` files into `data/raw/figshare/` → run `src/data/make_subset.py`) and Option B (install/configure Kaggle CLI or Colab CLI).

## Done and verified
- All 4 DoubtNet architecture phases pushed (`7cd6815`).
- Added local `.zip` auto-extraction to `src/data/prepare_figshare.py`.
- Created `src/data/make_subset.py` (builds a class-balanced, patient-level ~10 MB subset capped by size with 0 PID leakage) and added `test_create_balanced_subset_preserves_classes_and_budget`.
- Verification: `.venv/bin/python -m pytest -v` → **`25 passed in 36.62s`**.
- Verified `data/raw/` is still empty (waiting on user browser download since `ndownloader.figshare.com` returns 403 to automated scripts).

## In progress
- Waiting on user:
  1. Download Figshare `.zip` files from browser (`10.6084/m9.figshare.1512427`) into `data/raw/figshare/`.
  2. Choose **Kaggle CLI** or **Colab CLI** for Option B.

## Exact next action
- Once Figshare `.zip` files are in `data/raw/figshare/`:
  1. Run `.venv/bin/python -m src.data.prepare_figshare --raw-dir data/raw/figshare`
  2. Run `.venv/bin/python -m src.data.make_subset --max-mb 10.0`
- Install & configure whichever cloud CLI (**Kaggle** or **Colab**) the user chooses.

## Plan of the previous agent and why
- Built balanced 10 MB subset tooling safely with synthetic verification first while obeying local CPU-only training rules and avoiding anti-bot bypass on Figshare 403.

## Failed attempts (do not repeat)
- Never download Figshare zip URLs with `urllib` (403 Forbidden).

## Open questions for the humans
- Put Figshare `.zip` files into `data/raw/figshare/`?
- Choose **Kaggle CLI** or **Colab CLI**?

## Last commit hash
- Base before this commit: `7cd6815`
