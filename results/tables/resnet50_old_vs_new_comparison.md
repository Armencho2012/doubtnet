# ResNet-50 Old (`resnet50_main`) vs New (`resnet50_fg_aug`) Comparison

- **Figshare internal test:** Unpaired: resnet50_main used Kaggle split.csv (460 test slices, 34 patients); resnet50_fg_aug used Colab split.csv (499 test slices, 34 patients).
- **BraTS external test:** Paired on identical 13,445 slices / 2,247 patients with 1,000 stratified patient-cluster bootstrap draws (seed=4027).

## 1. Figshare Internal Test (Deep Ensemble + TS, Unpaired)

| Metric | Old (`resnet50_main`, n=460) | New (`resnet50_fg_aug`, n=499) |
|---|---:|---:|
| Accuracy | 0.9587 | 0.9459 |
| Macro-F1 | 0.9515 | 0.9472 |
| Glioma Recall | 0.9813 | 0.8910 |
| Meningioma Recall | 0.8585 | 0.9787 |
| Pituitary Recall | 1.0000 | 0.9932 |
| ECE (15-bin) ↓ | 0.0310 | 0.0165 |
| Error AUROC ↑ | 0.9600 | 0.8328 |

## 2. BraTS 2023 External Test (Deep Ensemble, Paired n=13,445 slices / 2,247 patients)

| Metric | Old (`resnet50_main`) | New (`resnet50_fg_aug`) | Paired Diff (New - Old) | Paired 95% CI |
|---|---:|---:|---:|---|
| Accuracy | 0.6862 | 0.7508 | +0.0646 | [0.0557, 0.0736] |
| Macro-F1 (Gli/Men) | 0.6906 | 0.7489 | +0.0582 | [0.0493, 0.0673] |
| ECE (15-bin) ↓ | 0.1502 | 0.0969 | -0.0533 | [-0.0629, -0.0441] |
| Error AUROC ↑ | 0.6950 | 0.7161 | +0.0212 | [0.0067, 0.0356] |
| Pituitary FPR ↓ | 0.0129 | 0.0000 | -0.0129 | [-0.0158, -0.0104] |
| Glioma Recall | 0.6258 | 0.7519 | +0.1262 | [0.1138, 0.1402] |
| Meningioma Recall | 0.7626 | 0.7495 | -0.0131 | [-0.0250, -0.0017] |
