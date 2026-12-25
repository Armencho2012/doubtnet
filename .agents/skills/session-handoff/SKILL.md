---
name: session-handoff
description: Session start, checkpointing, and end-of-session handoff protocol for multi-session work in DoubtNet.
---

# Session Handoff Protocol

Follow this protocol in every DoubtNet work session. It keeps multi-session AI work honest, reproducible, and safe against token limits.

## At session start
1. Read `AGENTS.md`, `.agents/state/CHECKPOINT.md`, and `.agents/state/PLAN.md`.
2. Run `git status` and `git log -5 --oneline`.
3. Tell the user where we are before editing any file.
4. If `CHECKPOINT.md` disagrees with the actual code or git state, trust the code, then fix `CHECKPOINT.md`.

## Before each task
- Write your short plan and exact next action into `.agents/state/CHECKPOINT.md`.
- Assume you may run out of tokens without warning.

## After each small task
1. Run the code or test that proves the change works.
2. Update `.agents/state/CHECKPOINT.md` (done & verified with command, in progress, exact next action, failed attempts if any).
3. Update `.agents/state/PLAN.md` if a step status changed.

## At end of session
1. Add a new entry at the bottom of `LOGBOOK.md` (date, name, Done, Why, Result, Problems, AI help, Next). Never rewrite old entries.
2. Update `README.md` only when setup, usage, layout, or status really changed.
3. If any decision contradicts the PDFs in `Documents/`, tell the user explicitly. Do not silently change them.
4. Commit small working changes locally. Ask before pushing, deleting files, or installing large packages.
