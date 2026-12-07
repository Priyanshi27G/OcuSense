# OcuSense (HemoLens) — Software Requirements Specification & System Design

## 1. Purpose & Clinical Scope
**OcuSense** is an AI-assisted, non-invasive anaemia screening and haemoglobin (Hb) estimation platform engineered for community health workers (ASHAs), Primary Health Centres (PHCs), and District Medical Officers. Aligned with **UN SDG 3 (Good Health & Well-Being)** and **Anaemia Mukt Bharat**, OcuSense estimates Hb concentration (g/dL) from a smartphone macro photograph of the pulled-down **lower palpebral conjunctiva**, quantifies uncertainty with calibrated **90% conformal prediction intervals**, applies **WHO 2024 age/sex/pregnancy-specific cutoffs**, and generates bilingual-ready clinical referral PDFs.

> **Clinical Safety Boundary:** OcuSense is a screening-support triage tool, not a replacement for laboratory Complete Blood Count (CBC) diagnostics.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Capacitor Android App / Web PWA\n(Live Eyelid Guide + Offline Queue)"] -->|HTTPS JSON / Multipart| B["FastAPI REST API\n(JWT RBAC + Swagger /docs)"]
    B --> C["Quality Gate\n(Blur, Brightness, Specular Glare, Resolution)"]
    C --> D["ROI Segmenter\n(CompactUNet / Alpha Mask / Manual BBox)"]
    D --> E["Color Normalizer\n(Shades-of-Gray Minkowski p=6)"]
    E --> F1["Tabular Biomarkers\n(39 Color + Microvascular Features -> HistGradientBoosting)"]
    E --> F2["Deep Vision\n(ConjunctivaCNNRegressor + Exact GAP-Linear CAM)"]
    F1 --> G["Weighted Hybrid Ensemble + Split Conformal 90% CI"]
    F2 --> G
    G --> H["WHO 2024 Triage & Anaemia Mukt Bharat Advice"]
    H --> I["SQLite / SQLAlchemy ORM + ReportLab PDF + Leaflet GIS Dashboard"]
```

---

## 3. Core Functional Modules

### 3.1 ML Pipeline (`ml/src/hemolens_core/`)
- `quality.py`: Checks Laplacian variance blur, luminance window, specular glare ratio, ROI area coverage, and spatial resolution before running prediction (`rejected_quality` HTTP 422 on failure).
- `unet_model.py` & `segmentation.py`: Runs the trained 4-stage `CompactUNet` for full-eye photographs, exact alpha-channel extraction for pre-isolated mucosal crops, and supports interactive manual bounding boxes (`manual_bbox`) or OpenCV CIELAB Otsu fallback.
- `color.py` & `features.py`: Applies illumination-invariant **Shades-of-Gray (Minkowski $p=6$)** white balancing and extracts **39** colour/pallor/texture/demographic features (CIELAB $L^*, a^*, b^*$, erythema index $\log_{10}(R/G)$, high-hue ratio, $YC_rC_b$, sclera contrast, Shannon entropy, and green-channel spatial vessel gradients).
- `cnn_regressor.py` & `cam.py`: Runs `ConjunctivaCNNRegressor` with Global Average Pooling -> Linear head so exact Class Activation Maps (CAM) highlight vascular zones driving each Hb score.
- `severity.py`: Implements **WHO 2024 Haemoglobin Cutoffs** across infants (6–23m: 10.5 g/dL), children (24–59m: 11.0, 5–11y: 11.5), non-pregnant females & adolescents (12.0), adult males >= 15y (13.0), and pregnancy trimesters (T1: 11.0, T2: 10.5, T3: 11.0), flagging cases whose 90% prediction interval straddles the cutoff as `borderline`.

### 3.2 Backend Service (`backend/app/`)
- **Framework**: FastAPI (`fastapi_app.py`) served by Uvicorn with interactive OpenAPI/Swagger documentation at `/docs`.
- **Database**: SQLAlchemy 2.0 ORM (`orm_models.py`), Alembic migrations (`backend/alembic/`), and deterministic Indore District demo seed data (`PHC Sanwer`, `CHC Mhow`, `PHC Depalpur`, `SHC Hatod`).
- **RBAC**: PBKDF2-SHA256 salted credentials + HS256 JWT tokens separating `asha` (facility-scoped capture & patient management), `supervisor` (cross-facility analytics, GIS map, CBC agreement verification, CSV exports), and `admin` (model governance).
- **Reporting**: ReportLab A4 PDF generator (`report_service.py`) embedding segmented ROI & CNN CAM thumbnails, conformal bounds, biomarker explanations, nutrition counselling, and medical disclaimers.

### 3.3 Mobile App & Supervisor PWA (`frontend/`)
- React 18 + TypeScript + Vite PWA (`vite-plugin-pwa` offline caching + IndexedDB queued capture sync) packaged via **Capacitor 6** into `frontend/android/` (`in.ocusense.screening`, `OcuSense`) with native camera, GPS geolocation, and persistent backend server URL configuration.

---

## 4. Relational Database Schema Summary
- `facilities (id, name, block, district, state, lat, lon)`
- `users (id, full_name, phone, email, password_hash, role, facility_id, is_active, created_at)`
- `patients (id, patient_code, display_name, age_years, sex, is_pregnant, trimester, village, facility_id, created_by, consent_at, created_at)`
- `model_versions (id, version, metrics_json, metadata_json, is_active, created_at)`
- `screenings (id, patient_id, performed_by, model_version_id, status, hb_pred, hb_low, hb_high, anemia_prob, severity, threshold_used, borderline, roi_source, quality_json, top_features_json, lat, lon, original_key, roi_key, heatmap_key, report_key, latency_ms, captured_at, created_at)`
- `reviews (id, screening_id, reviewer_id, lab_hb, decision, remark, created_at)`
- `audit_logs (id, user_id, action, entity, entity_id, ip, created_at)`
