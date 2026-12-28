# Checkpoint

## Last updated
- Date: 2026-12-27
- Agent / model: Antigravity (Gemini Hydrogen)

## Current step
- **Step 8 (`done`) — `resnet50_fg_aug` Colab GPU training & frozen BraTS eval complete and verified locally.**
  - All 3 seed `best.pt` weights, logs, configs, `environment_colab.txt`, internal metrics/figures (`results/runs/resnet50_fg_aug/`), and BraTS predictions/gate/metrics (`results/runs/brats_fg_aug/`) downloaded and verified locally; Colab session `doubtnet` stopped.

## Done and verified
- Local `pytest -q`: `27 passed in 34.22s`.
- Internal Figshare test (`resnet50_fg_aug`, Deep Ensemble+TS): `94.59%` Acc, `0.9472` Macro-F1, `0.0165` ECE, `0.8328` Error AUROC.
- External BraTS (`13,445` slices / `2,247` patients, 10/10 gate passed): `deep_ensemble` `75.08%` Acc (95% CI `73.71–76.44%`), `temperature_scaling` `75.20%` Acc (95% CI `73.83–76.58%`), `ECE 0.0382`, `0.0` pituitary FPR (up from `68.6%` in `resnet50_main`).

## Exact next action
1. Proceed to Step 12 (final tables/figures/report/abstract) or commit local `resnet50_fg_aug` code/results (keeping weights/data gitignored).

## Last commit hash
- `0ea816a`

## 2026-12-28 — Website and README status update
- Verified the four Figshare Deep Ensemble accuracy values in each run's `tables/results_summary.json` and BraTS accuracy / Error AUROC values in the two external-evaluation JSON files.
- Updated bilingual `docs/index.html` and `README.md` with experimental status, current data/method summary, results, and limitations.
- `git diff --check -- docs/index.html README.md` passed. No tests, staging, commit, or deployment performed.
- Exact next action: review the displayed diff; after approval, explicitly stage `docs/index.html` and `README.md`. The six source result JSONs are already tracked and unchanged.
