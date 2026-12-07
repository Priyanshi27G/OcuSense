# OcuSense — Quantitative Model Evaluation & Ablation Report

This report documents the empirical results produced by running `ml/scripts/train_segmentation.py` and `ml/scripts/train_hb_models.py` on patient/group-isolated clinical cohorts with zero test leakage.

---

## 1. Cohort Exploratory Data Analysis (`CP-AnemiC`, `n = 708`)
- Valid linked clinical observations: **708 patients** (`train/CV = 601`, locked `test = 107`).
- Laboratory Hb range: **3.10 – 15.00 g/dL** (cohort mean: **10.36 g/dL**).

![CP-AnemiC Cohort EDA and Biomarker Correlation](figures/eda_hb_distribution.png)

---

## 2. Lower Palpebral Conjunctiva Segmentation (`Anemia-seg`, `n = 411`)
Group-isolated split (`train = 287`, `val = 62`, locked `test = 62`). Training `CompactUNet` (`1.81M` parameters, BCE + Soft-Dice loss, 28 epochs on CPU) vs classical OpenCV CIELAB $a^*$ Otsu thresholding:

- **Classical OpenCV Otsu (Test):** Dice = `0.5305 ± 0.2056`, IoU = `0.3845`
- **Trained `CompactUNet` (Test):** Dice = **`0.7672 ± 0.0903`**, IoU = **`0.6305`**, Pixel Precision = `0.7780`, Pixel Recall = `0.7966`, CPU Latency = `25.3 ms/image`.

![Segmentation Comparison: Classical OpenCV vs CompactUNet](figures/segmentation_comparison.png)

---

## 3. Haemoglobin Estimation Benchmark (5-Fold Stratified CV, `n = 601`)
Nine regression baselines and ensembles evaluated on identical fold indices:
- Best single tabular model: `RandomForest` (`MAE = 1.5157 g/dL`, `r = 0.4976`) and `HistGradientBoosting` (`MAE = 1.5503 g/dL`, `r = 0.4723`).
- Standalone `ConjunctivaCNN`: `MAE = 1.6159 g/dL`, `r = 0.3604`.
- **Hybrid Ensemble (`0.60 * HistGradientBoosting + 0.40 * ConjunctivaCNN`):** Achieved best overall CV error **`MAE = 1.5045 g/dL`**, **`RMSE = 1.9406 g/dL`**, **`r = 0.4996`**, outperforming `DummyMean` (`1.7776 g/dL`) by `-0.273 g/dL`.

![5-Fold Cross-Validation Benchmark](figures/model_benchmark_cv.png)

---

## 4. Ablation & Cross-Region Domain Shift Studies
1. **Illumination Normalization:** On `CP-AnemiC` pre-cropped inputs under HGB CV, Raw RGB (`MAE = 1.4766 g/dL`) outperformed global Shades-of-Gray `p=6` (`MAE = 1.5503 g/dL`) slightly because `CP-AnemiC` images already have isolated background lighting; Shades-of-Gray remains valuable for heterogeneous camera white-balance robustness in smartphone deployment.
2. **Feature Groups:** Color+Pallor features (`MAE = 1.5289`), +Texture (`MAE = 1.5442`), +Demographics (`MAE = 1.5503`).
3. **Cross-Region Leave-One-Region-Out (LORO):**
   - `Bono` (`n = 107`): MAE = `1.4238 g/dL` ($r = 0.4917$)
   - `Ashanti` (`n = 261`): MAE = `1.5369 g/dL` ($r = 0.4314$)
   - `Upper East` (`n = 80`): MAE = `1.5713 g/dL` ($r = 0.5931$)
   - `Bono-East` (`n = 153`): MAE = `1.6672 g/dL` ($r = 0.3551$)

![Normalization, Feature Groups, and Cross-Region LORO Ablations](figures/ablation_studies.png)

---

## 5. Locked Held-Out Test Evaluation (`n = 107`)

### 5.1 Parity & Bland-Altman Agreement
- **Hybrid Ensemble Locked Test:** MAE = **`1.5312 g/dL`**, RMSE = **`2.0480 g/dL`**, Pearson **$r = 0.5370$**, within ±1.5 g/dL = **`60.75%`**.

![Locked Test Parity and Bland-Altman Plot](figures/test_parity_and_residuals.png)

### 5.2 Clinical Anaemia Screening ROC & Confusion Matrix
- **ROC-AUC:** **`0.8694`**
- **PR-AUC:** **`0.8654`**
- At screening cutoff `< 11.0 g/dL`: **Sensitivity = `100.0%`**, Specificity = `47.7%`.
- At optimal Youden cutoff (`10.46 g/dL`): **Sensitivity = `87.3%`**, **Specificity = `75.0%`**.

![Clinical Anaemia ROC, PR Curve & Confusion Matrix](figures/clinical_roc_confusion.png)

### 5.3 Split Conformal Uncertainty Calibration
- Out-of-fold finite-sample 90% quantile (`n = 601`): **`q90 = +/- 3.101 g/dL`**.
- Locked test empirical coverage (`n = 107`): **`85.98%`**.

![90% Conformal Calibration & Residual Distribution](figures/calibration_and_conformal.png)

---

## 6. Explainability: Permutation Importance & CNN CAM Saliency
Top drivers on the locked test set include `hsv_v_mean`, `color_entropy_a`, `high_hue_ratio`, `rgb_r_std`, `lab_l_mean`, `lab_a_p90`, and `rgb_g_mean`, matching physiological vascular pallor signatures.

![Top-15 Biomarker Permutation Importance](figures/feature_importance_shap.png)

![Exact CNN Class Activation Maps (Anemic vs Non-Anemic Test Cases)](figures/cam_explainability_examples.png)
