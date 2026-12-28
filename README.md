# DoubtNet

**Լեզու / Language:** [Հայերեն](#հայերեն) · [English](#english)

---

<a name="հայերեն"></a>
## Հայերեն

Անորոշության գնահատմամբ ուղեղի ուռուցքի MRI դասակարգման հետազոտական նախատիպ։

DoubtNet-ը կանխատեսում է ուղեղի ուռուցքի տիպը (գլիոմա, մենինգիոմա կամ հիպոֆիզ), գնահատում է կանխատեսման անորոշությունը և կասկածելի դեպքերը ուղղորդում է ռադիոլոգի վերանայման համար։

> **Միայն հետազոտական նախատիպ է։** Այն ախտորոշիչ գործիք չէ և չի փոխարինում բժշկին։ Համակարգը ենթադրում է, որ պատկերում ուռուցք արդեն առկա է․ այն չի կարող տարբերակել առողջ ուղեղը ուռուցքից։

**Կարգավիճակ․** Փորձարարական փուլ։ Figshare-ի երեք բազային մոդելների 3-seed փորձարկումն ու BraTS 2023 GLI/MEN արտաքին գնահատումն ավարտված են։ `resnet50_fg_aug`-ը հետագա փորձարարական տարբերակ է։ Deep Ensemble-ի ամփոփ արդյունքները ներկայացված են ստորև։

- **Հեղինակ․** Արմեն Ասլիկյան (անհատական աշակերտական հետազոտական նախագիծ, ԱԻ գործիքների՝ Antigravity և Codex օգնությամբ կոդի, թեստերի և փաստաթղթավորման ձևավորման հարցում)
- **Կայք և պահոց․** [https://doubtnet.netlify.app](https://doubtnet.netlify.app) · [GitHub](https://github.com/Armencho2012/doubtnet)

### Հետազոտության հարց

Երբ մոդելը փորձարկվում է անկախ աղբյուրի (BraTS 2023) տվյալների վրա, որքանո՞վ է փոխվում արդյունավետությունը, և որքանո՞վ են անորոշության գնահատման մեթոդները (Temperature Scaling, MC Dropout, Deep Ensembles) օգնում բացահայտել հավանական սխալները։

### Տվյալներ

| Դեր | Հավաքածու | Դասեր |
|---|---|---|
| Train / Val / Ներքին Test | Figshare ուղեղի ուռուցքների հավաքածու (Jun Cheng), ըստ հիվանդի ID-ի բաժանմամբ, DOI `10.6084/m9.figshare.1512427` | գլիոմա, մենինգիոմա, հիպոֆիզ |
| Արտաքին գնահատում | BraTS 2023 GLI և MEN, T1c կտրվածքներ (Synapse-ով) | գլիոմա, մենինգիոմա |

Տվյալները ներառված չեն Git պահոցում։ Kaggle Brain Tumor MRI, BRISC-2025, Br35H և Bhuvaji հավաքածուները **չեն օգտագործվում** որպես արտաքին թեստ, քանի որ համընկնում են Figshare-ի հետ (տվյալների արտահոսք)։

### Արդյունքներ․ Deep Ensemble

| Մոդել | Figshare ճշգրտություն (%) | BraTS ճշգրտություն (%) | BraTS Error AUROC |
|---|---:|---:|---:|
| ResNet-18 | 96.52 | 58.53 | 0.688 |
| ResNet-50 | 96.96 | 68.62 | 0.695 |
| EfficientNet-B0 | 96.96 | 61.49 | 0.740 |
| ResNet-50 FG+Aug | 94.99 | 75.08 | 0.716 |

### Մեթոդաբանություն և գնահատման կանոններ

- **Մոդելներ․** ResNet-18, ResNet-50, EfficientNet-B0 և `resnet50_fg_aug` (foreground-only նորմալացում, train-only domain-shift աուգմենտացիա)
- **Անորոշություն և բացատրելիություն․** Temperature Scaling, MC Dropout, Deep Ensembles, Grad-CAM++ համեմատություն ուռուցքի դիմակի հետ (վերլուծությունն առայժմ անորոշ է)
- **Չափանիշներ․** Accuracy, Macro-F1, Per-class Recall, ECE, AURC, Error Detection AUROC՝ 1,000 patient-level bootstrap 95% վստահության միջակայքերով
- **Գնահատում․** բազային մոդելների և FG+Aug-ի ներքին թեստային բաժանումները տարբեր են․ FG+Aug-ը նախագծվել է BraTS արդյունքները տեսնելուց հետո և դիտարկվում է որպես փորձարարական տարբերակ։

### Սահմանափակումներ

- Համակարգը հետազոտական նախատիպ է, ոչ թե ախտորոշիչ գործիք․ չի կարող որոշել՝ ուռուցք կա՞, թե՞ ոչ։
- BraTS-ում միայն գլիոմայի և մենինգիոմայի դասերն են․ միշտ գլիոմա կանխատեսելը տալիս է 55.8% ճշգրտություն։
- BraTS պատկերները skull-stripped են, իսկ Figshare պատկերները՝ ոչ։
- FG+Aug-ը մշակվել է BraTS արդյունքները տեսնելուց հետո, ուստի փորձարարական է, և դրա ներքին թեստային բաժանումը տարբերվում է բազային մոդելներից։
- Սխալների հայտնաբերումը սահմանափակ է․ Grad-CAM++ վերլուծությունն առայժմ անորոշ է։

### Պահոցի կառուցվածք

```
configs/     YAML կարգավորումներ յուրաքանչյուր փորձի համար
src/         data, models, training, uncertainty, explain, utils
notebooks/   EDA և ամպային GPU վազքներ (Colab / Kaggle)
tests/       ավտոմատ թեստեր (ներառյալ patient-level բաժանումը)
results/     աղյուսակներ, գրաֆիկներ, չափումներ (կշիռները՝ gitignored)
app/         տեղային Streamlit triage դեմո
docs/        նախագծի փաստաթղթեր (docs/final/, docs/submission/, docs/reference/)
isef/        ձևաթղթեր և թույլտվություններ (ստորագրվածները՝ gitignored)
data/        հում և մշակված տվյալներ (gitignored, բացի split.csv և DATA_LOG.md)
```

### Տեղադրում և գործարկում

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu --no-deps -r requirements-cpu.txt
.venv/bin/python -m pytest -v
.venv/bin/streamlit run app/triage_app.py
```

Մանրամասն աշխատանքային մատյանը տես [LOGBOOK.md](LOGBOOK.md) ֆայլում։

---

<a name="english"></a>
## English

Uncertainty-aware brain tumor classification on MRI.

DoubtNet predicts a tumor type (glioma, meningioma, or pituitary), estimates prediction uncertainty, and flags doubtful cases for radiologist review.

> **Research prototype only.** It is not a diagnostic tool and does not replace a doctor. It assumes a tumor is present: it cannot tell whether a scan is healthy.

**Status:** Experimental phase. Three-seed Figshare runs and BraTS 2023 GLI/MEN external evaluation are complete for the three baseline models. `resnet50_fg_aug` is an exploratory follow-up. Deep Ensemble summary results are listed below.

- **Author:** Armen Aslikyan (individual student research project, with AI assistance from Antigravity and Codex for code structuring, tests, and documentation)
- **Website & Repository:** [https://doubtnet.netlify.app](https://doubtnet.netlify.app) · [GitHub](https://github.com/Armencho2012/doubtnet)

### Research question

How does performance change on data from an independent source (BraTS 2023), and how well do uncertainty methods (Temperature Scaling, MC Dropout, Deep Ensembles) help identify likely errors?

### Data

| Role | Dataset | Classes |
|---|---|---|
| Train / val / internal test | Figshare brain tumor dataset (Jun Cheng), split by patient ID, DOI `10.6084/m9.figshare.1512427` | glioma, meningioma, pituitary |
| External evaluation | BraTS 2023 GLI and MEN, T1c slices (via Synapse) | glioma, meningioma |

Data is not included in this repository. Kaggle Brain Tumor MRI Dataset, BRISC-2025, Br35H, and Bhuvaji are **not** used as external tests because they overlap with Figshare (data leakage).

### Results: Deep Ensemble

| Model | Figshare accuracy (%) | BraTS accuracy (%) | BraTS Error AUROC |
|---|---:|---:|---:|
| ResNet-18 | 96.52 | 58.53 | 0.688 |
| ResNet-50 | 96.96 | 68.62 | 0.695 |
| EfficientNet-B0 | 96.96 | 61.49 | 0.740 |
| ResNet-50 FG+Aug | 94.99 | 75.08 | 0.716 |

### Method and evaluation rules

- **Models:** ResNet-18, ResNet-50, EfficientNet-B0, and `resnet50_fg_aug` (foreground-only normalization and train-only domain-shift augmentation)
- **Uncertainty & explainability:** Temperature Scaling, MC Dropout, Deep Ensembles, and Grad-CAM++ compared against tumor masks (analysis is currently inconclusive)
- **Metrics:** Accuracy, Macro-F1, Per-class Recall, ECE, AURC, and Error Detection AUROC with 1,000 patient-level bootstrap 95% CIs
- **Evaluation:** Baseline and FG+Aug experiments used different internal test splits. FG+Aug was designed after seeing BraTS results, so it is exploratory.

### Limitations

- Research prototype, not a diagnostic tool; it cannot tell whether a tumor is present.
- BraTS has only glioma and meningioma; always predicting glioma gives 55.8% accuracy.
- BraTS images are skull-stripped; Figshare images are not.
- FG+Aug was designed after seeing BraTS results, so it is exploratory, and it used a different internal test split from the baselines.
- Error detection is limited; Grad-CAM++ analysis is currently inconclusive.

### Repository layout

```
configs/     one YAML file per experiment
src/         data, models, training, uncertainty, explain, utils
notebooks/   EDA and cloud GPU runners (Colab / Kaggle)
tests/       automated checks, including patient-level split
results/     tables, figures, metrics (weights gitignored)
app/         local Streamlit triage demo
docs/        project documents (docs/final/, docs/submission/, docs/reference/)
isef/        forms and approvals (signed forms gitignored)
data/        raw and processed data (gitignored except split.csv and DATA_LOG.md)
```

### Setup and running

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu --no-deps -r requirements-cpu.txt
.venv/bin/python -m pytest -v
.venv/bin/streamlit run app/triage_app.py
```

See [LOGBOOK.md](LOGBOOK.md) for the full session log.
