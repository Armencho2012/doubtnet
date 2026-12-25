# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Helium (Medium)

## Current step
- Step 1 complete (`done`). Waiting on ISEF approvals (Gates G1–G5) before Step 2.

## Done and verified
- Safe two-step CPU install verified in fresh temp venv (`uv pip check` compatible, `pytest` 7/7 passed in 4.22s), committed at `0975d46`.
- Cloud-training rules documented in `AGENTS.md` and `PLAN.md`.
- Updated `PLAN.md` Step 5 & Cloud Training Rules with:
  - `requirements-cloud.txt` deferred until baseline training step (exact pins once cloud runtime is chosen).
  - Code must also run on the cloud runtime's Python version.
  - Every cloud run must save its Python version and `pip freeze`.
  - Long Colab CLI runs must set `--timeout` (default is 30.0 s).

## In progress
- None.

## Exact next action
- Do NOT create `requirements-cloud.txt` yet.
- Do NOT install/log in/upload to Colab or Kaggle, and do NOT start Step 2 (real Figshare data), until the user confirms ISEF approval (Gates G1–G4 in `PLAN.md`).
- User requested: push to GitHub with every change.

## Plan of the previous agent and why
- Kept local Python 3.14.4 pins untouched, deferred `requirements-cloud.txt` until Step 5 when the actual cloud runtime is chosen, and recorded cloud runtime safety notes in `PLAN.md`.

## Failed attempts (do not repeat)
- Earlier `uv pip install -r requirements-cpu.txt` with `--extra-index-url` and without `--index-strategy unsafe-best-match` failed on `filelock==4.7.0`. Use the documented two-step `--no-deps` install instead.

## Open questions for the humans
- ISEF/SRC approvals (Gates G1–G5) before any real data download or training.
- Team roles in `CONTRIBUTING.md` and MIT `LICENSE` confirmation.

## Last commit hash
- Base before this commit: `0975d46` (`Use safe two-step CPU install and document cloud-training rules`)
