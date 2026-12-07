# Model Card — `ocusense-v1.0.0`

## 1. Model Details
- **Model Name / Version:** `ocusense-v1.0.0` (OcuSense, formerly HemoLens)
- **Task:** Non-invasive palpebral conjunctiva segmentation, continuous haemoglobin (Hb) estimation (`g/dL`), calibrated 90% prediction interval estimation, and WHO 2024 anaemia screening triage.
- **Pipeline Components:**
  1. **Segmentation (`unet_segmenter.pt`):** 4-stage `CompactUNet` (`1,812,017` parameters, `160x160` RGB input, BCE + Soft-Dice loss, CPU latency `25.3 ms/image`), with alpha-mask extraction for pre-isolated crops and interactive manual bounding-box override.
  2. **Illumination Normalization & Feature Extraction:** Shades-of-Gray Minkowski ($p=6$) white balance followed by 39 colour, pallor, CIELAB, erythema, $YC_rC_b$, HSV, microvascular gradient, and demographic features.
  3. **Hb Hybrid Ensemble (`tabular_pipeline.joblib` + `cnn_regressor.pt`):** Weighted blend (`0.6 * HistGradientBoostingRegressor + 0.4 * ConjunctivaCNNRegressor`, weight tuned strictly on 5-fold OOF validation predictions).
  4. **Explainability:** Exact GAP $\rightarrow$ Linear Class Activation Maps (CAM) from `ConjunctivaCNNRegressor` plus directional biomarker attributions relative to training median baselines.
  5. **Uncertainty Quantification:** Split conformal prediction half-width (`q90 = +/- 3.101 g/dL`) calibrated on 5-fold out-of-fold residuals (`n = 601`).

---

## 2. Training & Evaluation Data Provenance
1. **`Anemia-seg` (`bharath56858/Anemia-seg`, Apache-2.0)**
   - **Total Valid Samples:** 411 full-eye images with YOLO polygon annotations.
   - **Isolation Strategy:** Augmentation-group isolated splits (`train=287`, `val=62`, `test=62`), verified zero group overlap (`tr_g`, `va_g`, `te_g` disjoint).
2. **`CP-AnemiC` (`dawahealth/anaemia-conjunctival`)**
   - **Total Samples:** 708 paediatric clinical conjunctiva images (`Age(Months)`, `GENDER`, laboratory `HB_LEVEL` range `3.1 – 15.0 g/dL`, mean `10.36 g/dL`) across Ghanaian regional hospitals (`Ashanti`, `Bono`, `Bono-East`, `Upper East`).
   - **Isolation Strategy:** Hb-quantile stratified 15% locked test split (`n=107`) and 5-fold stratified CV on training split (`n=601`), zero patient ID leakage.

---

## 3. Verified Quantitative Performance

### 3.1 Conjunctiva Segmentation (`Anemia-seg`, Held-Out Test `n = 62`)
| Method | Dice Mean ± SD | IoU Mean | Pixel Precision | Pixel Recall |
| :--- | :---: | :---: | :---: | :---: |
| Classical OpenCV (CIELAB $a^*$ + Otsu) | `0.5305 ± 0.2056` | `0.3845` | `0.5559` | `0.5481` |
| **Trained `CompactUNet` (CPU)** | **`0.7672 ± 0.0903`** | **`0.6305`** | **`0.7780`** | **`0.7966`** |

### 3.2 Haemoglobin Estimation — 5-Fold Stratified CV (`CP-AnemiC` Train, `n = 601`)
| Model | MAE (g/dL) | RMSE (g/dL) | Pearson $r$ | Within ±1.0 g/dL | Within ±1.5 g/dL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DummyMean` | 1.778 | 2.236 | -0.035 | 34.4% | 46.6% |
| `ElasticNet` | 1.735 | 2.207 | 0.163 | 35.6% | 50.4% |
| `Ridge` | 1.710 | 2.178 | 0.228 | 36.1% | 52.3% |
| `ConjunctivaCNN` | 1.616 | 2.087 | 0.360 | 39.6% | 54.9% |
| `SVR_RBF` | 1.557 | 2.057 | 0.402 | 42.9% | 59.1% |
| `HistGradientBoosting` | 1.550 | 1.985 | 0.472 | 41.4% | 57.6% |
| `ExtraTrees` | 1.521 | 1.940 | 0.497 | 40.6% | 58.9% |
| `RandomForest` | 1.516 | 1.940 | 0.498 | 42.1% | 58.6% |
| **`HybridEnsemble (0.6 HGB + 0.4 CNN)`** | **`1.505`** | **`1.941`** | **`0.500`** | **`43.6%`** | **`59.2%`** |

### 3.3 Locked Held-Out Test Performance (`CP-AnemiC` Test, `n = 107`)
- **Hybrid Ensemble Regression:** MAE = **`1.5312 g/dL`**, RMSE = **`2.0480 g/dL`**, Pearson $r$ = **`0.5370`**, $R^2$ = **`0.2627`**, Within ±1.5 g/dL = **`60.75%`**
- **Anaemia Classification (`anemic_clinical`):**
  - **ROC-AUC:** **`0.8694`** | **PR-AUC:** **`0.8654`**
  - **Sensitivity @ Hb < 11.0 g/dL:** **`100.0%`** (Specificity: `47.7%`)
  - **Optimal Youden Cutoff (`10.46 g/dL`):** Sensitivity **`87.3%`**, Specificity **`75.0%`**
- **Split Conformal Uncertainty:** Calibrated `q90 = +/- 3.101 g/dL`; Locked test empirical coverage = **`85.98%`**.

---

## 4. Limitations, Domain Shift & Ethical Guardrails
1. **Population Shift:** `CP-AnemiC` primarily covers Ghanaian paediatric subjects (`Hb 3.1–15.0 g/dL`). Adult, pregnant, and South Asian rural cohorts require site-specific prospective CBC calibration reviews via the Supervisor dashboard before clinical deployment.
2. **Illumination & Glare Sensitivity:** Even with Shades-of-Gray normalization and glare checks, harsh direct flash or poor autofocus degrades redness estimation; failed quality gates return HTTP `422` without guessing Hb.
3. **Clinical Use Boundary:** Designed strictly as an ASHA triage & referral decision-support tool — **not a replacement for laboratory CBC blood testing**.
