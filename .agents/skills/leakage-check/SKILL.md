---
name: leakage-check
description: How to verify patient-level splits and prevent data leakage in DoubtNet (internal splits and external tests).
---

# Leakage Check

Data leakage makes a model look much better than it really is. Always verify both internal splits and external test sets.

## 1. Internal patient-level split check
Every image row in metadata must have: `image`, `label`, `pid`.

Verify all of the following (automated in `tests/test_split.py`):
- **No PID overlap:** The sets of `pid` values in `train`, `val`, and `test` are pairwise disjoint.
  - `train_pids & val_pids == set()`
  - `train_pids & test_pids == set()`
  - `val_pids & test_pids == set()`
- **Complete, unique assignment:** Every input image appears in exactly one row of the split CSV, with a split in `{train, val, test}`.
- **Reproducibility:** Running `src/data/make_split.py` twice with the same `--seed` produces identical assignments.
- **No missing PIDs:** Fail loudly if any `pid` is empty or `NaN`. (That is why Hugging Face copies of Figshare without PID must not be used.)
- **Class balance check:** Print patient counts and image counts per class for each split, because splitting by patient can slightly shift exact ratios.

## 2. External test leakage rules
- **Forbidden as external tests:** Kaggle Brain Tumor MRI Dataset, BRISC-2025, Br35H, Bhuvaji. They overlap with Figshare.
- **Cross-dataset duplicate check (Step 4):** After ISEF approval and once both Figshare and BraTS T1c slices are prepared, run perceptual hashing (`imagehash`) between Figshare and BraTS and save the overlap table under `results/tables/`.
- **Test-set discipline:** Never use `test` results (internal or external) to pick a model, hyperparameter, checkpoint, or triage threshold. Use `val` only.
