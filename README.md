# DoubtNet

**Լեզու / Language:** [Հայերեն](#հայերեն) · [English](#english)

---

<a name="հայերեն"></a>
## Հայերեն

Անորոշության գնահատմամբ ուղեղի ուռուցքի MRI դասակարգման հետազոտական նախատիպ։

DoubtNet-ը կանխատեսում է ուղեղի ուռուցքի տիպը (գլիոմա, մենինգիոմա կամ հիպոֆիզ), գնահատում է կանխատեսման անորոշությունը և կասկածելի դեպքերը ուղղորդում է ռադիոլոգի վերանայման համար։

> **Միայն հետազոտական նախատիպ է։** Այն ախտորոշիչ գործիք չէ և չի փոխարինում բժշկին։ Համակարգը ենթադրում է, որ պատկերում ուռուցք արդեն առկա է․ այն չի կարող տարբերակել առողջ ուղեղը ուռուցքից։

**Կարգավիճակ․** Ավարտված են Figshare տվյալների պատրաստումը (233 հիվանդ, 3,064 կտրվածք), 3 բազային մոդելների 3-seed վարժեցումը (ResNet-18, ResNet-50, EfficientNet-B0), անորոշության գնահատումը (Temperature Scaling, MC Dropout, Deep Ensembles), Grad-CAM++ ստուգումը, BraTS 2023 GLI/MEN արտաքին թեստավորումը (13,445 կտրվածք, 2,247 հիվանդ, 10/10 NIfTI կողմնորոշման ստուգումով) և նոր foreground-only նորմալացմամբ ու train-only աուգմենտացիայով `resnet50_fg_aug` փորձը Colab T4 GPU-ում (արտաքին ճշգրտությունը բարձրացավ 68.6%-ից մինչև 75.08% Deep Ensemble / 75.20% TS)։ Տեղային Streamlit դեմոն պատրաստ է (`app/triage_app.py`), իսկ առցանց տեղակայումը նախատեսված է հետագա փուլում։

- **Հեղինակ․** Արմեն Ասլիկյան (անհատական աշակերտական հետազոտական նախագիծ, ԱԻ գործիքների՝ Antigravity և Codex օգնությամբ կոդի, թեստերի և փաստաթղթավորման ձևավորման հարցում)
- **Կայք և պահոց․** [https://doubtnet.netlify.app](https://doubtnet.netlify.app) · [GitHub](https://github.com/Armencho2012/doubtnet)

### Հետազոտության հարց

Երբ մոդելը փորձարկվում է անկախ աղբյուրի (BraTS 2023) տվյալների վրա, որքանո՞վ է նվազում արդյունավետությունը, և անորոշության գնահատման ո՞ր մեթոդն է (Temperature Scaling, MC Dropout, Deep Ensembles) ամենալավը զգուշացնում հնարավոր սխալների մասին։

### Տվյալներ

| Դեր | Հավաքածու | Դասեր |
|---|---|---|
| Train / Val / Ներքին Test | Figshare ուղեղի ուռուցքների հավաքածու (Jun Cheng), DOI `10.6084/m9.figshare.1512427` | գլիոմա, մենինգիոմա, հիպոֆիզ |
| Արտաքին Test | BraTS 2023 GLI և MEN, T1c կտրվածքներ (Synapse-ով) | գլիոմա, մենինգիոմա |

Տվյալները ներառված չեն Git պահոցում։ Kaggle Brain Tumor MRI, BRISC-2025, Br35H և Bhuvaji հավաքածուները **չեն օգտագործվում** որպես արտաքին թեստ, քանի որ համընկնում են Figshare-ի հետ (տվյալների արտահոսք)։

### Մեթոդաբանություն և գնահատման կանոններ

- **Մոդելներ․** ResNet-18, ResNet-50, EfficientNet-B0 և `resnet50_fg_aug` (ImageNet նախավարժեցված)
- **Անորոշություն և բացատրելիություն․** Temperature Scaling, MC Dropout, Deep Ensembles, Grad-CAM++ համեմատություն ուռուցքի դիմակի հետ
- **Չափանիշներ․** Accuracy, Macro-F1, Per-class Recall, ECE, AURC, Error Detection AUROC՝ 1,000 patient-level bootstrap 95% վստահության միջակայքերով
- **Կանոններ․** խիստ patient-level բաժանում (`pid`), ընտրություն միայն `val`-ով, ≥3 seed (միջին ± շեղում), ձախողված փորձերի պահպանում, Figshare–BraTS MD5/pHash ստուգում

### Սահմանափակումներ

- BraTS հավաքածուում բացակայում են հիպոֆիզի դասը և առողջ ուղեղի պատկերները։
- BraTS սկանավորումները 3D են և skull-stripped, ուստի ճշգրտության անկումը արտացոլում է ինչպես աղբյուրային, այնպես էլ նախամշակման տարբերությունը։
- Փոքր (<5 մմ) օջախների հայտնաբերումը դուրս է հիմնական շրջանակից։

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

**Status:** Completed Figshare data preparation (233 patients, 3,064 slices), 3-seed training of three baseline backbones (ResNet-18, ResNet-50, EfficientNet-B0), uncertainty evaluation (Temperature Scaling, MC Dropout, Deep Ensembles), Grad-CAM++ mask audit, post-fix BraTS 2023 GLI/MEN external testing (13,445 slices, 2,247 patients, 10/10 NIfTI orientation gate), and the `resnet50_fg_aug` experiment with foreground-only normalization and train-only domain-shift augmentations on Colab T4 GPU (external accuracy improved from 68.6% to 75.08% Deep Ensemble / 75.20% TS). The local Streamlit demo (`app/triage_app.py`) is ready; online deployment is planned as future work.

- **Author:** Armen Aslikyan (individual student research project, with AI assistance from Antigravity and Codex for code structuring, tests, and documentation)
- **Website & Repository:** [https://doubtnet.netlify.app](https://doubtnet.netlify.app) · [GitHub](https://github.com/Armencho2012/doubtnet)

### Research question

How much does performance drop on data from an independent source (BraTS 2023), and which uncertainty method (Temperature Scaling, MC Dropout, Deep Ensembles) best warns about likely errors?

### Data

| Role | Dataset | Classes |
|---|---|---|
| Train / val / internal test | Figshare brain tumor dataset (Jun Cheng), DOI `10.6084/m9.figshare.1512427` | glioma, meningioma, pituitary |
| External test | BraTS 2023 GLI and MEN, T1c slices (via Synapse) | glioma, meningioma |

Data is not included in this repository. Kaggle Brain Tumor MRI Dataset, BRISC-2025, Br35H, and Bhuvaji are **not** used as external tests because they overlap with Figshare (data leakage).

### Method and evaluation rules

- **Models:** ResNet-18, ResNet-50, EfficientNet-B0, and `resnet50_fg_aug` (pretrained on ImageNet)
- **Uncertainty & explainability:** Temperature Scaling, MC Dropout, Deep Ensembles, and Grad-CAM++ compared against tumor masks
- **Metrics:** Accuracy, Macro-F1, Per-class Recall, ECE, AURC, and Error Detection AUROC with 1,000 patient-level bootstrap 95% CIs
- **Rules:** strict patient-level split (`pid`), model/threshold selection on `val` only, ≥3 seeds (mean ± std), failed runs preserved, Figshare–BraTS MD5/pHash audit

### Limitations

- BraTS has no pituitary class and no healthy scans.
- BraTS scans are 3D and skull-stripped, so performance drop mixes preprocessing differences with cross-source domain shift.
- Small-lesion (<5 mm) detection is outside the core scope.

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
