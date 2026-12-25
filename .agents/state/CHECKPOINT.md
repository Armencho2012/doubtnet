# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Helium (Medium)

## Current step
- Step 1 follow-up complete (`done`). Safe two-step CPU install verified, cloud-training rules recorded, CLI comparison & version check delivered. Waiting on ISEF approvals and user decision on a separate cloud requirements file.

## Done and verified
- Removed duplicate skill ignore lines in `.gitignore`.
- Replaced `unsafe-best-match` CPU install with a safe two-step install in `requirements-cpu.txt` and `README.md`:
  1. `uv pip install --python <venv>/bin/python -r requirements.txt` (PyPI only, 24 packages)
  2. `uv pip install --python <venv>/bin/python --index-url https://download.pytorch.org/whl/cpu --no-deps -r requirements-cpu.txt` (PyTorch CPU index only, `torch==2.16.0+cpu`)
- Tested from scratch in `/tmp/doubtnet-cpu-safe-test` (removed afterwards):
  - `uv pip check --python "$TMPVENV/bin/python"` → `Checked 25 packages in 0.92ms — All installed packages are compatible`.
  - Import check → `python: 3.14.4 torch: 2.16.0+cpu cuda: False`.
  - `pytest -v` → `7 passed in 4.22s`.
- Recorded cloud-training rules (Colab/Kaggle via CLI where possible, code stays local, download & verify outputs before closing session, resumable checkpoints) in `AGENTS.md` and `PLAN.md`.
- Compared official `google-colab-cli` and Kaggle CLI from docs only (no install, login, or upload).
- Checked pinned versions vs. published Colab runtime snapshots and Kaggle `docker-python` (no downgrades made).

## In progress
- None.

## Exact next action
- Wait for user approval on proposing/creating a separate cloud requirements file (e.g., `requirements-cloud.txt`) if targeting Colab Python 3.12/3.13 or Kaggle's preinstalled stack.
- Do NOT install/log in/upload to Colab or Kaggle, and do NOT start Step 2 (real Figshare data), until the user approves and confirms ISEF approval (Gates G1–G4).

## Plan of the previous agent and why
- Eliminated `unsafe-best-match` per user request, verified dependency consistency with `uv pip check`, recorded cloud-training policy, and documented Colab vs. Kaggle CLI + version differences honestly without downgrading local pins.

## Failed attempts (do not repeat)
- Earlier `uv pip install -r requirements-cpu.txt` using `--extra-index-url` without `--index-strategy unsafe-best-match` failed on `filelock==4.7.0`. Replaced permanently with the two-step `--no-deps` install.

## Open questions for the humans
- Approve creating a separate `requirements-cloud.txt` (unpinned or aligned to Colab/Kaggle runtime) without touching local pins?
- Check live Kaggle container versions once approved/logged in (exact current Kaggle `python`/`torch`/`numpy` pins could not be verified from search snippets alone).
- ISEF/SRC approvals (Gates G1–G5) before any real data download or training.
- Team roles in `CONTRIBUTING.md` and MIT `LICENSE` confirmation.

## Last commit hash
- Base before this commit: `81ee1a4` (`Add approved skills (gitignored), split CPU/GPU requirements, update PLAN`)
