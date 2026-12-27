# BraTS external evaluation — post-fix

Orientation gate: passed on the exact 5 glioma + 5 meningioma v14 cases from NIfTI, across axial/coronal/sagittal. No training or tuning. Inference ran on CPU, using seeds 42, 123, 2027; the saved validation temperatures; 30 head-only MC Dropout passes; and a 1,000-replicate stratified patient bootstrap.

| Backbone | Deep-ensemble accuracy (patient 95% CI) | Macro-F1 | Glioma recall | Meningioma recall | ECE | Error AUROC | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 58.5% (57.3–59.6%) | 0.5568 | 29.7% | 94.9% | 0.2555 | 0.6879 | 0.2520 |
| ResNet-50 | 68.6% (67.0–70.2%) | 0.6906 | 62.6% | 76.3% | 0.1502 | 0.6950 | 0.1897 |
| EfficientNet-B0 | 61.5% (60.1–63.0%) | 0.6542 | 55.5% | 69.0% | 0.0823 | 0.7404 | 0.2098 |

Compared with rounded v12 pre-fix accuracy: ResNet-18 +4.7 points, ResNet-50 +1.7, EfficientNet-B0 +3.7. All remain below 80%.

## Softmax baseline and paired method comparison

Softmax baseline is the mean of the three individual seeds' uncalibrated softmax metrics (mean ± seed SD); it is not pooled into a three-seed ensemble. Paired CIs use the same 1,000 stratified patient-bootstrap draws for both methods.

| Backbone | Softmax baseline accuracy | TS accuracy | MC Dropout accuracy | Deep ensemble accuracy | Deep ensemble − baseline, paired 95% CI |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 59.2% ± 5.5% | 58.8% | 58.6% | 58.5% | −0.67 pp [−1.05, −0.29] |
| ResNet-50 | 67.5% ± 1.7% | 68.5% | 68.6% | 68.6% | +1.12 pp [+0.71, +1.58] |
| EfficientNet-B0 | 58.0% ± 5.9% | 61.6% | 61.5% | 61.5% | +3.52 pp [+3.03, +3.99] |

All pairwise patient-bootstrap differences for accuracy, macro-F1, ECE, AURC, error AUROC, and class recalls are in `brats_method_comparisons_postfix.json`.

Dataset: 13,445 slices from 2,247 patients. Glioma counts are exactly 2,502 slices in each plane. Meningioma counts are 1,983 axial, 1,978 coronal, and 1,978 sagittal.

Leakage: 0 exact MD5 overlaps; all 18 pHash distance-4 candidate pairs were visually reviewed and none appeared to be the same underlying MRI slice. This clears the flagged pairs, not every possible near-duplicate. Review sheets are saved locally under `results/figures/` and the aggregate review is `brats_phash_visual_review_postfix.json`.

The Kaggle run log confirms successful completion on CPU in 12,538 seconds (about 3 h 29 min), with no traceback. It is saved locally as `results/logs/brats_postfix_kaggle.log` and is not committed.
