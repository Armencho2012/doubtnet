# Security Policy

DoubtNet is a student research prototype. It is **not** for clinical use.

## Reporting a problem

If you find a leaked token, personal or patient data, or a security issue, please do not open a public issue. Email **[team contact email]**.

We are a student team and will reply as soon as we can.

## Data and privacy

- Medical images are not stored in this repository.
- Use only datasets whose terms we have checked. Never try to identify a patient.
- Do not upload real patient scans to the demo app.

## Secrets

- Keep API keys and Synapse tokens out of code, notebooks and Git.
- If a secret is committed, revoke it immediately. Deleting the file is not enough, because it stays in Git history.

## Model files

Loading an untrusted checkpoint can run malicious code. Load only files you trust, and use `torch.load(..., weights_only=True)`.

## Dependencies

Library versions are pinned in `requirements.txt`. Review changes to them in pull requests.
