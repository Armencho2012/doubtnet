---
name: explain-to-judges
description: Explain new DoubtNet code and design choices in simple words for high-school ISEF/EUCYS students and list likely judge questions.
---

# Explain to Judges

The team members are high-school students who know Python and are learning PyTorch. Every piece of code you write should be easy for them to understand and defend to ISEF/EUCYS judges.

## When explaining code
1. **One-sentence purpose:** What problem does this file solve?
2. **Simple walkthrough:** Explain the key steps in plain English without unnecessary jargon. If you use a PyTorch/ML term (e.g., `seed`, `GroupShuffleSplit`, `early stopping`, `BatchNorm`), briefly define it.
3. **Why this way (and not the naive way):** Highlight the scientific/methodological reason (e.g., why splitting by `pid` instead of randomly by image matters).
4. **How we proved it works:** Point to the exact test/command and its real output.
5. **Limitations / honest caveats:** State clearly what the code does *not* do yet (e.g., synthetic data only, CPU only, not a diagnostic tool).

## Likely judge questions
End each code explanation with 3–5 realistic judge questions and short, honest answers grounded in our actual code and PDFs (never invent numbers or results).
