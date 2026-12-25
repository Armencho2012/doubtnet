# Contributing to DoubtNet

This guide is for the three team members.

## Roles

| Member | Owns | Main folders |
|---|---|---|
| [Name 1] | Data, patient-level split, leakage check | `src/data/`, `tests/` |
| [Name 2] | Models and training | `src/models/`, `src/training/`, `configs/` |
| [Name 3] | Uncertainty, evaluation, ISEF documents | `src/uncertainty/`, `isef/`, `docs/` |

Everyone must be able to explain the whole project to judges.

## Git workflow

1. Do not push directly to `main`.
2. Create a branch for each task: `data/prepare-figshare`, `model/resnet50`, `unc/mc-dropout`.
3. Write short, specific commit messages: `Add patient-level split`.
4. Open a pull request. Another member reviews it before merging.

## Code rules

- Use clear names and short comments.
- Put settings (seed, learning rate, model) in `configs/`, not in the code.
- Pin new libraries with exact versions in `requirements.txt`.
- Never commit data, model weights, tokens or signed forms.

## Research rules

- One patient ID belongs to only one of train, validation or test.
- Never use test results to choose a model, setting or threshold.
- Run final experiments with at least 3 seeds and report mean ± std.
- Keep failed runs and note why they failed.
- Do not change `split.csv` after training starts without a team decision and a logbook entry.

## Before merging

- [ ] The code runs from a clean start
- [ ] Tests pass, including the split test
- [ ] The reviewer understands what the code does
- [ ] `LOGBOOK.md` is updated

## Logbook

After each work session, add:

```
## YYYY-MM-DD, name
Done:
Why:
Result:
Problems:
Next:
```

## AI tools

Record in the logbook where AI tools helped with code or text. Check the current official ISEF and EUCYS rules on AI use and disclosure.

## ISEF approvals

If the research plan changes (data, method or research question), ask your supervisor or SRC whether re-approval is needed **before** continuing.
