# DoubtNet

Uncertainty-aware brain tumor classification on MRI.

DoubtNet predicts a tumor type (glioma, meningioma or pituitary), estimates how uncertain it is, and flags doubtful cases for a radiologist.

> **Research prototype only.** It is not a diagnostic tool and does not replace a doctor. It assumes a tumor is present: it cannot tell whether a scan is healthy.

**Status:** End-to-end DoubtNet architecture & synthetic smoke pipeline complete (`24/24` tests passing on CPU; real Figshare/BraTS training runs on Colab/Kaggle GPU). No real data downloaded and no real models trained on laptop yet.

## Research question

How much does performance drop on data from an independent source, and which uncertainty method (temperature scaling, MC Dropout, Deep Ensembles) best warns about likely errors?

## Data

| Role | Dataset | Classes |
|---|---|---|
| Train / validation / internal test | Figshare brain tumor dataset (Jun Cheng), DOI `10.6084/m9.figshare.1512427` | glioma, meningioma, pituitary |
| External test | BraTS 2023 GLI and MEN, T1c slices (via Synapse) | glioma, meningioma |

Access and license terms must be checked before use. Data is not included in this repository.

**Not used as external tests:** Kaggle Brain Tumor MRI Dataset, BRISC-2025, Br35H, Bhuvaji. They overlap with Figshare (data leakage).

## Method

- **Models:** ResNet-18 (baseline), ResNet-50 (main), EfficientNet-B0 (comparison), pretrained on ImageNet
- **Uncertainty:** temperature scaling, MC Dropout, Deep Ensembles
- **Metrics:** per-class recall, macro-F1, AUC, ECE, AUROC for correct vs. wrong predictions, risk-coverage curves
- **Explainability (secondary):** Grad-CAM compared with tumor masks

## Evaluation rules

1. Split by patient ID, so no patient appears in more than one set.
2. Select models, hyperparameters and the triage threshold on validation data only.
3. Report mean ± std over at least 3 seeds.
4. Keep and report failed runs.
5. Check Figshare against BraTS for duplicate images.

## Limitations

- BraTS has no pituitary class and no healthy scans.
- BraTS scans are 3D and skull-stripped, so a performance drop mixes preprocessing differences with other domain shift.
- Small-lesion detection is outside the core scope.

## Repository layout

```
configs/     one YAML file per experiment
src/         data, models, training, uncertainty, explain, utils
notebooks/   exploratory data analysis
tests/       checks, including patient-level split
results/     tables, figures, failed runs
app/         triage demo
docs/        abstract, poster, report
isef/        forms, research plan, approvals, licenses
data/        raw and processed data (not in Git)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Choose the requirements file that matches your machine:

- **Local CPU-only laptop** (safe two-step install — no mixed indexes, no `unsafe-best-match`):
  ```bash
  # 1. Shared dependencies from PyPI only
  uv pip install --python .venv/bin/python -r requirements.txt
  # 2. Only torch from the PyTorch CPU index, with --no-deps
  uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu --no-deps -r requirements-cpu.txt
  # 3. Verify dependency consistency
  uv pip check --python .venv/bin/python
  ```
  *(With `pip`, replace `uv pip install --python .venv/bin/python` with `pip install`.)*
- **Local NVIDIA GPU machine** (installs PyTorch with CUDA from PyPI):
  ```bash
  pip install -r requirements-gpu.txt
  ```
- **Kaggle / Colab** (keep the preinstalled GPU PyTorch; install shared packages only):
  ```bash
  pip install -r requirements.txt
  ```

Run all tests (synthetic data only, CPU-safe):

```bash
.venv/bin/python -m pytest -v
```

Launch the interactive Streamlit clinical triage demo:

```bash
.venv/bin/streamlit run app/triage_app.py
```

Run full 3-seed GPU training, calibration, Grad-CAM++, figure generation, and `.docx` export on **Google Colab or Kaggle GPU** (never on CPU laptop):

- Open [notebooks/doubtnet_gpu_runner.ipynb](notebooks/doubtnet_gpu_runner.ipynb) in Colab/Kaggle with GPU enabled, or run:
  ```bash
  python -m notebooks.doubtnet_gpu_runner --config configs/resnet18_baseline.yaml --download-figshare
  ```
- Download `doubtnet_gpu_artifacts.zip` before closing your cloud session.

## Progress

See [LOGBOOK.md](LOGBOOK.md).
