# Checkpoint

## Last updated
- Date: 2026-12-25
- Agent / model: Antigravity / Gemini Helium (Medium)

## Current step
- Step 1 complete (`done`). Stopped after Step 1 as requested.

## Done and verified
- Agent memory created: `AGENTS.md`, `CLAUDE.md`, `.agents/state/PLAN.md`, `.agents/state/CHECKPOINT.md`.
- Three local project skills created: `.agents/skills/session-handoff/SKILL.md`, `.agents/skills/leakage-check/SKILL.md`, `.agents/skills/explain-to-judges/SKILL.md`.
- `anthropics/skills` inspected at commit `719bc4d770751e89b8937629f83a2f87bcdef070` (scratch only, NOT copied into repo yet). Both `skills/pdf/LICENSE.txt` and `skills/skill-creator/LICENSE.txt` are Apache 2.0.
- README layout folders created with `.gitkeep` in empty tracked folders; `Code/` left untouched.
- `.venv` created with Python `3.14.4` and CPU-only PyTorch (`torch==2.16.0+cpu`), pinned in `requirements.txt`.
  - Verification: `.venv/bin/python -c "import sys, torch, numpy, pandas, sklearn, pytest; ..."` → `torch: 2.16.0+cpu cuda: False`, `numpy: 2.5.5`, `pandas: 3.1.2`, `sklearn: 1.10.0`, `pytest: 9.2.0`.
- Step 1 code and tests created: `src/utils/seed.py`, `src/data/make_split.py`, `tests/test_split.py` (synthetic metadata only).
  - Verification: `.venv/bin/python -m pytest -v` → `7 passed in 4.51s`.
- Updated `PLAN.md`, `LOGBOOK.md`, and `README.md` (status + pytest command).

## In progress
- Waiting for user OK on copying `pdf` and `skill-creator` from `anthropics/skills` into `.agents/skills/`, recording them in `.agents/skills/SOURCES.md`, and adding them to `.gitignore`.

## Exact next action
- After user approves `pdf` and `skill-creator` licenses/scripts: copy only those two folders from commit `719bc4d770751e89b8937629f83a2f87bcdef070` into `.agents/skills/`, write `.agents/skills/SOURCES.md`, and add `.agents/skills/pdf/` and `.agents/skills/skill-creator/` to `.gitignore`.
- Do NOT start Step 2 (real Figshare data) until the user confirms ISEF approval (Gates G1–G4 in `PLAN.md`).

## Plan of the previous agent and why
- Completed approved Parts A, B, C.1, and D (Step 1 only, synthetic data, CPU-only `.venv`). Paused before copying third-party skills as requested. Did not push to remote.

## Failed attempts (do not repeat)
- None.

## Open questions for the humans
- OK to copy `pdf` and `skill-creator` from `anthropics/skills` (`719bc4d770751e89b8937629f83a2f87bcdef070`) after reviewing their license files and script lists?
- When will ISEF/SRC approvals (Gates G1–G5) be ready to unblock Step 2?
- Should we push the local commit(s) to GitHub?
- Team roles in `CONTRIBUTING.md` and MIT `LICENSE` confirmation (from earlier logbook entry).

## Last commit hash
- Base before Step 1 commit: `83d9c25` (`Add logbook`)
