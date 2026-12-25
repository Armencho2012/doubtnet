# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Helium (Medium)

## Current step
- Step 1 complete (`done`). Third-party skills copied & gitignored. Requirements split for CPU/GPU/Colab. Waiting on ISEF approvals before Step 2.

## Done and verified
- Step 1 code, tests, agent memory, and 3 local skills committed at `e82f5ee`.
- Copied approved `pdf` and `skill-creator` skills from `https://github.com/anthropics/skills` commit `719bc4d770751e89b8937629f83a2f87bcdef070` into `.agents/skills/`; recorded source/commit/license in `.agents/skills/SOURCES.md`; added both folders to `.gitignore`. No scripts inside them were run.
- Split requirements into:
  - `requirements.txt` (shared exact-pinned deps, no `torch` — safe for Kaggle/Colab preinstalled GPU PyTorch)
  - `requirements-cpu.txt` (`--extra-index-url https://download.pytorch.org/whl/cpu` + `torch==2.16.0+cpu`)
  - `requirements-gpu.txt` (`torch==2.16.0` for local NVIDIA GPU machines)
- Tested clean CPU install from scratch in `/tmp/doubtnet-cpu-test-venv` (deleted afterwards):
  - `uv pip install --python "$TMPVENV/bin/python" --index-strategy unsafe-best-match -r requirements-cpu.txt` → installed 25 packages (`torch==2.16.0+cpu`, `cuda: False`).
  - `"$TMPVENV/bin/python" -m pytest -v` → `7 passed in 3.80s`.
- Documented CPU / GPU / Kaggle-Colab setup in `README.md`.
- Added note to `PLAN.md` Step 2: check class balance across `train`/`val`/`test` after loading real data, because `GroupShuffleSplit` does not stratify.

## In progress
- None.

## Exact next action
- Do NOT start Step 2 (real Figshare data) until the user confirms ISEF approval (Gates G1–G4 in `PLAN.md`).
- When ready, ask before pushing local commits to GitHub.

## Plan of the previous agent and why
- Completed user follow-ups: installed approved skills without executing their scripts, split CPU/GPU/Colab requirements so teammates and Kaggle/Colab can install cleanly, verified CPU install in a fresh temp venv, and documented the `GroupShuffleSplit` stratification caveat in `PLAN.md`.

## Failed attempts (do not repeat)
- Running `uv pip install -r requirements-cpu.txt` without `--index-strategy unsafe-best-match` fails because PyTorch's CPU index mirrors older versions of `filelock` and `uv` defaults to `first-index` precedence. Always pass `--index-strategy unsafe-best-match` with `uv` when installing `requirements-cpu.txt`.

## Open questions for the humans
- When will ISEF/SRC approvals (Gates G1–G5) be ready to unblock Step 2?
- Should we push local commits (`e82f5ee` and this commit) to GitHub?
- Team roles in `CONTRIBUTING.md` and MIT `LICENSE` confirmation (from earlier logbook entry).

## Last commit hash
- Base before this commit: `e82f5ee` (`Set up agent memory, local skills, and Step 1 (synthetic split)`)
