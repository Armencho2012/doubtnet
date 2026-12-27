# BraTS external evaluation — post-fix

Orientation gate: passed on the exact 5 glioma + 5 meningioma v14 cases from NIfTI, across axial/coronal/sagittal. No training or tuning. Inference ran on CPU, using seeds 42, 123, 2027; the saved validation temperatures; 30 head-only MC Dropout passes; and a 1,000-replicate stratified patient bootstrap.

| Backbone | Deep-ensemble accuracy (patient 95% CI) | Macro-F1 | Glioma recall | Meningioma recall | ECE | Error AUROC | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 58.5% (57.3–59.6%) | 0.5568 | 29.7% | 94.9% | 0.2555 | 0.6879 | 0.2520 |
| ResNet-50 | 68.6% (67.0–70.2%) | 0.6906 | 62.6% | 76.3% | 0.1502 | 0.6950 | 0.1897 |
| EfficientNet-B0 | 61.5% (60.1–63.0%) | 0.6542 | 55.5% | 69.0% | 0.0823 | 0.7404 | 0.2098 |

Compared with rounded v12 pre-fix accuracy: ResNet-18 +4.7 points, ResNet-50 +1.7, EfficientNet-B0 +3.7. All remain below 80%.

Dataset: 13,445 slices from 2,247 patients. Glioma counts are exactly 2,502 slices in each plane. Meningioma counts are 1,983 axial, 1,978 coronal, and 1,978 sagittal.

Leakage: 0 exact MD5 overlaps; 18 perceptual-hash matches at distance ≤4 need visual review before concluding there are no near duplicates. Detailed metrics/CIs are in `brats_external_eval_postfix.json`; match list is in `brats_figshare_leakage_postfix.json`.
