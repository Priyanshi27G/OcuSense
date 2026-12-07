# OcuSense *(formerly HemoLens)* — Non-Invasive AI Anaemia & Haemoglobin Screening Platform

**OcuSense** is an end-to-end, clinically grounded **UN SDG 3** screening platform (B.Tech Major Project) that estimates Blood Haemoglobin (`Hb` in `g/dL`) and WHO 2024 anaemia severity from a non-invasive smartphone photograph of the lower **palpebral conjunctiva**.

> **Disclaimer:** OcuSense is a screening-support triage prototype — NOT a medical diagnostic device and NOT a substitute for a laboratory Complete Blood Count (CBC) test.

---

## Key Capabilities
1. **Real-Data Deep Learning & Ensemble ML (`ocusense-v1.0.0`):**
   - **Automated Quality Gate:** Rejects blurry (Laplacian variance), under/over-exposed, glared, or low-resolution captures (`HTTP 422`).
   - **Conjunctiva Segmentation:** 4-stage `CompactUNet` (`1.81M` params) trained on `Anemia-seg` (`0.7672` Dice vs `0.5305` OpenCV Otsu baseline), plus alpha-mask extraction and interactive manual bounding-box override.
   - **Hybrid Hb Regressor & Explainability:** Shades-of-Gray ($p=6$) color normalization, 39 clinical/microvascular biomarkers (`HistGradientBoostingRegressor`), `ConjunctivaCNNRegressor` with exact GAP $\rightarrow$ Linear Class Activation Maps (`CAM`), and calibrated **90% Split Conformal Prediction Intervals** (`q90 = ±3.101 g/dL`).
   - **WHO 2024 Stratification & Anaemia Mukt Bharat Guidance:** Age, sex, and pregnancy-trimester specific cutoffs with automatic borderline flagging when the 90% interval straddles the clinical threshold.
2. **Production FastAPI + SQLAlchemy 2.0 + Alembic + ReportLab Backend:**
   - Interactive OpenAPI/Swagger UI at `/docs`, JSON & `multipart/form-data` uploads, RBAC JWT auth (`asha`, `supervisor`, `admin`), longitudinal patient Hb trends, de-identified CSV export, and single-page **ReportLab A4 PDF reports** embedding the segmented ROI and CNN CAM heatmaps.
3. **React 18 + TypeScript Vite PWA & Native Capacitor Android App (`frontend/android/`):**
   - Guided lower-eyelid camera capture, real held-out clinical test presets, IndexedDB offline capture queue for zero-connectivity rural zones, interactive **Leaflet GIS Surveillance Map** for District Medical Officers, and `.github/workflows/build-android-apk.yml` to build `OcuSense-debug.apk`.

---

## Verified Quantitative Results

| Evaluation Task | Dataset / Split | Key Verified Metrics |
| :--- | :--- | :--- |
| **Conjunctiva Segmentation** | `Anemia-seg` Locked Test (`n = 62`) | **`CompactUNet`: Dice `0.7672`, IoU `0.6305`** (vs OpenCV Otsu `0.5305` Dice) |
| **Hb Regression (5-Fold CV)** | `CP-AnemiC` Train (`n = 601`) | **`HybridEnsemble` (`0.6 HGB + 0.4 CNN`): MAE `1.505 g/dL`, `r = 0.500`** |
| **Hb Regression (Locked Test)** | `CP-AnemiC` Test (`n = 107`) | **MAE `1.531 g/dL`, RMSE `2.048 g/dL`, `r = 0.537`**, Within ±1.5 g/dL **`60.75%`** |
| **Anaemia Triage Classification** | `CP-AnemiC` Test (`n = 107`) | **ROC-AUC `0.8694`, PR-AUC `0.8654`**, Sensitivity/Spec @ Youden (`10.46 g/dL`): **`87.3%` / `75.0%`** |
| **90% Conformal Calibration** | OOF Cal (`n=601`) -> Test (`n=107`) | `q90 = ±3.101 g/dL`, **Empirical Test Coverage = `85.98%`** |

Full evaluation curves & figures are available in [Evaluation Report](docs/Evaluation_Report.md) and [Model Card](ml/artifacts/model_store/ocusense-v1.0.0/MODEL_CARD.md).

---

## Quickstart

### 1. Run the FastAPI Backend + PWA Server
```bash
/home/pinkparrot/HemoLens/.venv/bin/python backend/run_prototype.py --host 0.0.0.0 --port 8000
```
- **Web App & PWA:** `http://127.0.0.1:8000/`
- **Swagger Interactive API Docs:** `http://127.0.0.1:8000/docs`
- **Demo Accounts:**
  - ASHA Worker: `asha@hemolens.in` / `asha123`
  - Supervisor / Medical Officer: `doctor@hemolens.in` / `doctor123`
  - Admin: `admin@hemolens.in` / `admin123`

### 2. Re-run ML Data Prep, Training & Evaluation (Optional — Pre-trained Weights Included)
```bash
/home/pinkparrot/HemoLens/.venv/bin/python ml/scripts/download_and_prepare_data.py
/home/pinkparrot/HemoLens/.venv/bin/python ml/scripts/train_segmentation.py
/home/pinkparrot/HemoLens/.venv/bin/python ml/scripts/train_hb_models.py
```

### 3. Run the Automated Test Suite
```bash
PYTHONPATH=ml/src:backend /home/pinkparrot/HemoLens/.venv/bin/pytest tests/ -v
```

### 4. Build Web PWA & Sync Android Mobile Project
```bash
cd frontend
npm install
npm run build
npx cap sync android
```
See [Mobile App & Deployment Guide](docs/Mobile_App_and_Deployment_Guide.md) for connecting your phone over Wi-Fi and generating `OcuSense-debug.apk` via GitHub Actions or Android Studio.

---

## Repository Structure
- `ml/src/hemolens_core/`: Core ML package (`quality.py`, `segmentation.py`, `unet_model.py`, `color.py`, `features.py`, `cnn_regressor.py`, `cam.py`, `severity.py`, `predictor.py`).
- `ml/scripts/`: Reproducible training & evaluation scripts (`download_and_prepare_data.py`, `train_segmentation.py`, `train_hb_models.py`).
- `ml/artifacts/model_store/ocusense-v1.0.0/`: Trained PyTorch/scikit-learn weights, `metadata.json`, `segmentation_metrics.json`, `MODEL_CARD.md`.
- `backend/`: FastAPI (`fastapi_app.py`), SQLAlchemy ORM + Alembic migrations (`alembic/`), ReportLab PDF generator (`report_service.py`), Uvicorn launcher (`run_prototype.py`).
- `frontend/`: React 18 + TypeScript Vite PWA + Leaflet GIS + Capacitor Native Android project (`frontend/android/`).
- `docs/`: `Evaluation_Report.md`, `SRS_and_System_Design.md`, `Mobile_App_and_Deployment_Guide.md`, and 8 empirical figures in `docs/figures/`.
- `tests/`: Unit, API, ReportLab PDF, FastAPI multipart, trained model, and Alembic migration tests.
