# Մասնակցություն և կանոններ (Contributing to DoubtNet)

**Լեզու / Language:** [Հայերեն](#հայերեն) · [English](#english)

---

<a name="հայերեն"></a>
## Հայերեն

DoubtNet-ը անհատական հետազոտական նախագիծ է, որն իրականացնում է **Արմեն Ասլիկյանը** (բոլոր բաղադրիչները՝ տվյալների պատրաստում և արտահոսքի ստուգում `src/data/`, `tests/`, մոդելներ և ամպային վարժեցում `src/models/`, `src/training/`, `configs/`, անորոշության գնահատում և փաստաթղթավորում `src/uncertainty/`, `isef/`, `docs/`)։

### Աշխատանքային և կոդի կանոններ

- Օգտագործել հստակ անվանումներ և համառոտ մեկնաբանություններ։
- Բոլոր կարգավորումները (seed, learning rate, մոդել) պահել `configs/` ֆայլերում, ոչ թե կոդի մեջ։
- Նոր գրադարանների տարբերակները ֆիքսել `requirements.txt`-ում։
- Երբեք չտեղադրել Git-ում տվյալներ, մոդելի կշիռներ, token-ներ կամ ստորագրված ձևաթղթեր։

### Հետազոտական կանոններ

- Մեկ հիվանդի ID-ն (`pid`) պատկանում է միայն `train`, `val` կամ `test` խմբերից մեկին։
- Երբեք չօգտագործել `test` արդյունքները մոդել, կարգավորում կամ շեմ ընտրելու համար։
- Վերջնական փորձերը կատարել առնվազն 3 seed-ով և զեկուցել միջին ± շեղում։
- Պահպանել ձախողված փորձերը և նշել ձախողման պատճառը։
- Չփոխել `split.csv`-ը վարժեցումը սկսելուց հետո՝ առանց լոգբուկում գրանցելու։

### Աշխատանքային մատյան և ԱԻ օգնություն

- Յուրաքանչյուր աշխատանքային սեսիայից հետո ավելացնել նոր գրառում `LOGBOOK.md`-ում (թվական, կատարվածը, պատճառը, արդյունքը, խնդիրները, ԱԻ օգնությունը, հաջորդ քայլը)։
- Ազնվորեն նշել ԱԻ գործիքների (Antigravity / Codex) օգնությունը կոդի, թեստերի և տեքստերի հարցում։

---

<a name="english"></a>
## English

DoubtNet is an individual research project carried out by **Armen Aslikyan**, covering all components: data preparation and leakage checks (`src/data/`, `tests/`), models and cloud training (`src/models/`, `src/training/`, `configs/`), and uncertainty evaluation and documentation (`src/uncertainty/`, `isef/`, `docs/`).

### Workflow and code rules

- Use clear names and concise comments.
- Keep settings (seed, learning rate, model) in `configs/`, not hardcoded.
- Pin new library versions in `requirements.txt`.
- Never commit data, model weights, tokens, or signed forms.

### Research rules

- One patient ID (`pid`) belongs to only one of train, validation, or test.
- Never use test results to choose a model, setting, or threshold.
- Run final experiments with at least 3 seeds and report mean ± std.
- Keep failed runs and document why they failed.
- Do not change `split.csv` after training starts without recording it in the logbook.

### Logbook and AI disclosure

- After each work session, append a new entry to `LOGBOOK.md` (date, done, why, result, problems, AI help, next).
- Honestly disclose where AI tools (Antigravity / Codex) assisted with code, tests, or text.
