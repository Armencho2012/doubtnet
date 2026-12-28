# Անվտանգության քաղաքականություն (Security Policy)

**Լեզու / Language:** [Հայերեն](#հայերեն) · [English](#english)

---

<a name="հայերեն"></a>
## Հայերեն

DoubtNet-ը անհատական աշակերտական հետազոտական նախատիպ է (հեղինակ՝ Արմեն Ասլիկյան)։ Այն **նախատեսված չէ** կլինիկական կիրառման համար։

### Խնդրի մասին հաղորդում

Եթե հայտնաբերեք արտահոսած token, անձնական կամ հիվանդի տվյալներ կամ անվտանգության խնդիր, խնդրում ենք չբացել հանրային issue․ կապվեք GitHub-ի անվտանգության մասնավոր հաղորդման (Security Advisory) միջոցով։

### Տվյալներ և գաղտնիություն

- Բժշկական պատկերները չեն պահվում այս պահոցում։
- Օգտագործվում են միայն ստուգված արտոնագրով ապանույնականացված հավաքածուներ։ Երբեք չփորձել նույնականացնել հիվանդին։
- Չվերբեռնել իրական հիվանդների սկանավորումներ դեմո հավելվածում։

### Գաղտնի բանալիներ

- API բանալիները և Synapse token-ները պահել կոդից, նոթբուքներից և Git-ից դուրս (Colab/Kaggle Secrets կամ gitignored `.env`)։
- Եթե գաղտնիքը հայտնվել է Git-ում, անհապաղ չեղարկել այն (ֆայլը ջնջելը բավարար չէ, քանի որ այն մնում է պատմության մեջ)։

### Մոդելի ֆայլեր և կախվածություններ

Անվստահելի checkpoint-ների բեռնումը կարող է կատարել վնասակար կոդ․ բեռնել միայն վստահելի ֆայլեր և կիրառել `torch.load(..., weights_only=True)`։ Գրադարանների տարբերակները ֆիքսված են `requirements.txt`-ում։

---

<a name="english"></a>
## English

DoubtNet is an individual student research prototype (author: Armen Aslikyan). It is **not** for clinical use.

### Reporting a problem

If you find a leaked token, personal or patient data, or a security issue, please do not open a public issue; report it privately via a GitHub Security Advisory.

### Data and privacy

- Medical images are not stored in this repository.
- Use only de-identified datasets whose terms have been checked. Never try to identify a patient.
- Do not upload real patient scans to the demo app.

### Secrets

- Keep API keys and Synapse tokens out of code, notebooks, and Git (use Colab/Kaggle Secrets or a gitignored `.env`).
- If a secret is committed, revoke it immediately (deleting the file is not enough because it stays in Git history).

### Model files and dependencies

Loading an untrusted checkpoint can execute malicious code: load only trusted files and use `torch.load(..., weights_only=True)`. Library versions are pinned in `requirements.txt`.
