# HemoLens — Complete Implementation Plan & Roadmap

**AI-Assisted Non-Invasive Haemoglobin Estimation & Anaemia Screening Using Conjunctival Image Analysis**

| Item | Detail |
|---|---|
| Project type | B.Tech Major Project (CSE / IT), Indore Institute of Science & Technology |
| Duration | 13 weeks (~3 months), including 1 buffer week |
| Team (assumed) | 4 members (a 3-member version is given in §14) |
| Domain | Healthcare AI · Computer Vision · Machine Learning · Full-Stack Engineering |
| SDG alignment | SDG 3: Good Health & Well-Being (Target 3.8: universal health coverage; anaemia is a WHO Global Nutrition Target) |
| Budget | ₹0 (only free tiers and open-source tools) |
| Document status | v1.0. Plan only. **Implementation has not started yet** |

> **How to read this document:** Sections 1–4 cover *what* we build and *why*. Sections 5–13 cover *how* we build it (technical design). Sections 14–16 cover *who builds what and when*. Sections 17–21 cover AI policy, documentation, demo, viva and future scope. The appendices hold checklists and templates.

---

## Table of Contents

1. [TL;DR: The Project in One Page](#1-tldr--the-project-in-one-page)
2. [Analysis of Source Material & Decision Log](#2-analysis-of-source-material--decision-log)
3. [Problem Statement, Objectives & Scope (MoSCoW)](#3-problem-statement-objectives--scope-moscow)
4. [Final Technology Stack (with justification)](#4-final-technology-stack-with-justification)
5. [System Architecture](#5-system-architecture)
6. [Datasets & Data Strategy](#6-datasets--data-strategy)
7. [ML / CV Pipeline: Detailed Design](#7-ml--cv-pipeline--detailed-design)
8. [Backend Design (FastAPI)](#8-backend-design-fastapi)
9. [Frontend Design (React PWA + Dashboard)](#9-frontend-design-react-pwa--dashboard)
10. [PDF Health Report Module](#10-pdf-health-report-module)
11. [Privacy, Ethics & Medical Safety](#11-privacy-ethics--medical-safety)
12. [Testing Strategy](#12-testing-strategy)
13. [DevOps: Repo, CI/CD, Docker, Deployment](#13-devops--repo-cicd-docker-deployment)
14. [Team Structure & Responsibilities](#14-team-structure--responsibilities)
15. [Week-by-Week Roadmap (13 Weeks)](#15-week-by-week-roadmap-13-weeks)
16. [Risk Register](#16-risk-register)
17. [AI Usage Policy (Moderate Use)](#17-ai-usage-policy-moderate-use)
18. [Documentation & Academic Deliverables](#18-documentation--academic-deliverables)
19. [Final Demo Script](#19-final-demo-script)
20. [Viva Preparation: Expected Questions](#20-viva-preparation--expected-questions)
21. [Future Scope](#21-future-scope)
22. [References](#22-references)
23. [Appendices](#23-appendices)

---

## 1. TL;DR: The Project in One Page

**What:** A healthcare worker (for example an ASHA worker) photographs a patient's **pulled-down lower eyelid (palpebral conjunctiva)** with a phone. HemoLens then:

1. **Checks image quality** (blur, exposure, glare, eyelid visible or not). If quality is poor, it asks for a retake.
2. **Segments the conjunctiva** automatically with a trained **U-Net**.
3. **Normalises colour** to reduce the effect of lighting and camera differences.
4. **Estimates haemoglobin (g/dL)** with a **hybrid model** (hand-crafted colour/texture features + CNN embeddings → gradient boosting / CNN regression).
5. Reports an **uncertainty range** (for example *11.4 g/dL, 90% range 10.3–12.5*) using **conformal prediction**. If uncertainty is too high, the system **abstains**.
6. Maps the estimate to a **WHO age/sex/pregnancy-aware anaemia severity** (Normal / Mild / Moderate / Severe).
7. Shows **explainability** (a Grad-CAM/CAM heatmap of what the model looked at, plus SHAP feature importance).
8. Saves the screening with GPS, generates a **PDF health report**, and feeds a **web dashboard** with a **geographic anaemia heatmap** and analytics for supervisors.

**Why it is a strong Major Project:** It covers **real Computer Vision** (segmentation), **real ML research methodology** (regression, grouped cross-validation, Bland–Altman, cross-population testing, uncertainty, explainability), and **production-grade software engineering** (REST API, JWT + RBAC, PostgreSQL, PWA, Docker, CI/CD, cloud deployment). It also ties into a real Indian public-health problem (NFHS-5: ~57% of women and ~67% of children aged 6–59 months are anaemic; Anaemia Mukt Bharat programme).

**Honest framing (very important for viva):** HemoLens is a **screening-support research prototype**. It is **not** a diagnostic device and **not** a CBC replacement. Every result carries uncertainty, a quality status and a disclaimer.

```mermaid
flowchart LR
    A["ASHA Worker<br/>Phone PWA"] -->|"Eye photo + metadata"| B["FastAPI Backend"]
    B --> C["Quality Gate"]
    C -->|pass| D["U-Net ROI Segmentation"]
    C -->|fail| A
    D --> E["Colour Normalisation"]
    E --> F["Features + CNN"]
    F --> G["Hb Regressor + Conformal Interval"]
    G --> H["WHO Severity + Explainability"]
    H --> I[("PostgreSQL + Object Storage")]
    H -->|"JSON result + PDF"| A
    I --> J["Supervisor / Admin Dashboard<br/>Analytics + GIS Heatmap"]
```

---

## 2. Analysis of Source Material & Decision Log

We had three inputs: **Idea.txt** (tech-stack suggestion), **HemoLens.pptx** (an earlier minor-project proposal) and **two architecture pictures** (Overview.png, Workflow.png). They partly conflict. Below is what each one says and the decision we take.

### 2.1 What each source contributes

| Source | Key contents | Strengths | Gaps / Problems |
|---|---|---|---|
| **Idea.txt** | React + MUI, FastAPI, OpenCV, PyTorch, PostgreSQL, Vercel + Render, RF/XGBoost baseline + MobileNetV3/EfficientNet, regression problem, MAE/RMSE/R², disclaimer | Sensible, modern stack. Correctly calls it a **regression** problem. Stresses the need for paired Hb labels | Generic. No dataset named, no segmentation strategy, no uncertainty method, no timeline detail, no team plan |
| **PPT (10 slides)** | Title "AI-Assisted Anaemia Screening…", quality gate, ROI, colour features, **classifier** (LR/RF/SVM), Streamlit MVP, sensitivity/specificity/ROC-AUC, references (Eyes-defy-anemia, ImageHB, 2021 smartphone study) | Very good **scientific caution**, quality gate idea, correct metrics for screening | Scope is minor-project level (Streamlit, classification only). Title slide says *"Minor Project"* and must be updated to **Major** |
| **Overview.png** | ASHA worker use case, mobile app, FastAPI cloud, MediaPipe ROI, OpenCV LAB normalisation, MobileNetV2/ResNet50 regression, **Grad-CAM**, DB with **GPS**, **PDF report**, **geographic risk heatmap**, analytics, SDG 3 | Strong product vision and social impact story | Very ambitious. MediaPipe is unreliable for close-up eyelid photos. Flutter + React means two frontends |
| **Workflow.png** | Flutter app, on-device validation, multipart payload (image + age/gender/**pregnancy** + lat/lon + token), JWT, Pydantic, CORS + rate limiter, severity classifier, blob storage (cropped ROI + heatmap), PDF + diet advice, React + Tailwind dashboard, JSON response format | Very concrete API contract and layering | Mixes SQLite/Firebase/PostgreSQL and React/Flutter/Tailwind/MUI. Needs consolidation |

### 2.2 Decision log (conflicts resolved)

| # | Conflict | Decision | Reasoning |
|---|---|---|---|
| D1 | Regression (Idea.txt, pictures) vs Classification (PPT) | **Both.** Primary output is **Hb regression (g/dL)**. Severity is derived via WHO thresholds. A separate **anaemia-probability classifier** is reported with screening metrics | Regression is more informative. Screening metrics (sensitivity/specificity/AUC) are what doctors care about. Doing both is the scientifically complete choice |
| D2 | Flutter / React Native app vs React web | **One React codebase:** a **mobile-first PWA** (installable, camera access) for the field worker plus a **desktop dashboard** for supervisors/admins, with role-based routing. *Stretch:* wrap it as an Android APK with Capacitor | Two separate frontends (Flutter + React) is too much for 3 months. A PWA installs on Android, uses the camera and GPS, and works offline, so it still delivers the "mobile app" story |
| D3 | MediaPipe Face Mesh for ROI vs U-Net vs OpenCV | **U-Net segmentation** (trained on the Eyes-defy-anemia palpebral masks) as primary, plus a **classical OpenCV ROI** baseline for comparison, plus a **manual crop fallback** in the UI | Conjunctiva photos are close-ups where the full face is not visible, so Face Mesh often fails. Learned segmentation is reliable and is a real CV contribution. Comparing it with the classical baseline gives us a good result table |
| D4 | PostgreSQL vs SQLite vs Firebase | **PostgreSQL** (SQLAlchemy 2 + Alembic). SQLite only in unit tests | Relational data (users → patients → screenings → reviews), analytics queries, matches Idea.txt, industry standard |
| D5 | MUI vs Tailwind | **MUI (Material UI)** + MUI X DataGrid (free) | Ready-made components (tables, dialogs, forms) give faster dashboard development and a consistent look |
| D6 | Streamlit (PPT) vs React + FastAPI | **React + FastAPI** for the product. Streamlit is allowed **only as an internal "ML Lab" tool** for quick model testing (optional) | Major-project level calls for a proper client–server architecture |
| D7 | MobileNetV2 / ResNet50 / EfficientNet / MobileNetV3 | Benchmark **MobileNetV3-Large, EfficientNet-B0, ResNet-50**. Deploy the best accuracy/latency trade-off (likely MobileNetV3 or EfficientNet-B0) | A comparison table is academically valuable. A lightweight model is cheaper to serve |
| D8 | Grad-CAM in production needs PyTorch (heavy) | Use a **GAP → Linear head** so that **CAM equals Grad-CAM**. Export **feature maps as a second ONNX output** and compute the heatmap with NumPy. No PyTorch needed in production | Keeps the backend Docker image small. Fits free-tier hosting |
| D9 | Render (512 MB RAM) vs heavy ML | Serve models with **ONNX Runtime**. Host the backend on **Hugging Face Spaces (Docker)** or Render/Railway. **Supabase** for Postgres + image storage. **Vercel** for the frontend | ONNX Runtime is far lighter than PyTorch. HF Spaces' free CPU tier has much more RAM |
| D10 | "Exact Hb" claim (pictures) | Always show **estimate + interval + quality + disclaimer**. Never say "exact" | Scientific honesty. Examiners and doctors will challenge an "exact" claim |
| D11 | Collect our own patient data? | **No clinical data collection** without Institutional Ethics Committee (IEC) approval. Use **public labelled datasets**. Classmates' eye photos (with consent, no Hb label) may be used **only for usability / quality-gate testing** | Legal and ethical (ICMR guidelines, DPDP Act 2023). Not feasible in 3 months |
| D12 | Diet recommendations in PDF | **Static, rule-based, curated content** per severity (iron-rich foods, IFA advice per Anaemia Mukt Bharat), always ending with "consult a doctor" | No AI-generated medical advice. Deterministic and reviewable |

---

## 3. Problem Statement, Objectives & Scope (MoSCoW)

### 3.1 Problem statement (report-ready)

> Anaemia affects over half of Indian women and two-thirds of young children (NFHS-5), yet routine screening depends on invasive blood tests that need trained staff, consumables and laboratory access, which are often unavailable in rural areas. Clinicians traditionally assess **conjunctival pallor** visually, but this is subjective and has poor sensitivity. **HemoLens** investigates whether a smartphone photograph of the palpebral conjunctiva, processed by computer vision and machine learning, can provide an **objective, non-invasive, low-cost preliminary estimate of haemoglobin** with quantified uncertainty. It also gives health workers and supervisors a digital system to record, track and visualise screening outcomes.

### 3.2 Objectives (final, for the report and PPT)

1. **O1: Image acquisition & quality assurance.** Build a guided capture interface and an automated quality gate (blur, exposure, glare, resolution, ROI visibility) that rejects unusable images with actionable feedback.
2. **O2: Conjunctiva segmentation.** Train and evaluate a U-Net model for automatic palpebral-conjunctiva segmentation (target Dice ≥ 0.80) and compare it with a classical OpenCV baseline.
3. **O3: Haemoglobin estimation.** Engineer colour/texture features and train/compare classical ML, CNN and hybrid regressors under patient-grouped cross-validation. Report MAE, RMSE, R², Bland–Altman agreement and screening metrics.
4. **O4: Trustworthy output.** Provide calibrated prediction intervals (conformal prediction), abstention on low-confidence cases, WHO-guideline severity mapping and visual explanations (CAM/SHAP).
5. **O5: Deployable system.** Deliver a secure full-stack application (React PWA + FastAPI + PostgreSQL) with role-based access, patient history, PDF reports and a supervisor dashboard with geographic analytics, containerised and deployed on the cloud.

### 3.3 Scope: MoSCoW prioritisation

| Priority | Features |
|---|---|
| **MUST** (MVP; failing any of these means project failure) | Login with JWT + roles (ASHA / Supervisor / Admin) · Patient create/search · Image capture/upload · Quality gate with feedback · U-Net segmentation · Feature-based Hb regressor (baseline) · WHO severity mapping · Result screen with disclaimer · Screening history in PostgreSQL · Basic dashboard (KPIs + charts) · Model evaluation report (MAE/RMSE/R², sens/spec/AUC) · Docker Compose local run · Final report + PPT |
| **SHOULD** (expected at Major level) | CNN + hybrid models & comparison · Conformal prediction intervals + abstention · Grad-CAM/CAM heatmap · SHAP feature importance · PDF report · GIS heatmap (Leaflet) · Supervisor review / feedback (enter lab Hb) · Cross-dataset (population) evaluation · Cloud deployment · CI pipeline · PWA install |
| **COULD** (stretch; only if ahead of schedule) | Offline capture queue (IndexedDB sync) · Hindi + English (i18n) · Capacitor Android APK · QR code on PDF for report verification · Client-side pre-check of blur in browser · Streamlit ML Lab · Research paper submission |
| **WON'T** (explicitly out of scope; state in report) | Clinical deployment / medical certification · Own patient data collection with Hb labels · Native iOS app · Real-time video inference · LLM chatbot / AI-generated medical advice · Payment / hospital integration (HL7/FHIR) |

### 3.4 Success criteria

| Area | Criterion | Target |
|---|---|---|
| Segmentation | Dice on held-out test set (Eyes-defy-anemia) | ≥ 0.80 (stretch ≥ 0.85) |
| Hb regression | MAE on locked test set | ≤ 1.5 g/dL (stretch ≤ 1.2) |
| Screening | ROC-AUC for anaemia vs non-anaemia | ≥ 0.80 |
| Uncertainty | Empirical coverage of 90% conformal interval | 88–92% |
| Quality gate | Rejection of synthetically degraded images | ≥ 90% |
| System | End-to-end inference latency on CPU (p95) | < 3 s |
| Software | Backend test coverage (core modules) | ≥ 70% |
| Usability | System Usability Scale (5–8 test users) | ≥ 70 |

> ⚠️ **Targets are goals, not promises.** Published smartphone-conjunctiva studies typically report MAE around 1–1.5 g/dL on their own data. If our numbers come out worse, we **report them honestly with analysis** (dataset size, domain shift). That earns more marks than suspicious "99% accuracy", which usually signals **data leakage** (see §6.5).

---
## 4. Final Technology Stack (with justification)

### 4.1 Stack table

| Layer | Technology | Why | Rejected alternative |
|---|---|---|---|
| Field app (mobile) | **React 18 + Vite + TypeScript, PWA** (`vite-plugin-pwa`) | Single codebase, installable, camera + GPS APIs, offline capable | Flutter (second codebase, new language) |
| Dashboard | Same React app with role-based routes | Shared auth, components and API client | Separate app |
| UI kit | **MUI v5/v6** + MUI X DataGrid (free) | Fast, consistent, accessible | Tailwind (more manual work) |
| Server state | **TanStack Query** + Axios | Caching, retries, loading states | Redux (overkill) |
| Forms | react-hook-form + zod | Validation with less code | Formik |
| Charts | **Recharts** | Simple React charts | Chart.js |
| Maps | **Leaflet + react-leaflet + leaflet.heat**, OpenStreetMap tiles | Free, no API key | Google Maps (billing) |
| i18n (could) | react-i18next | Hindi/English | – |
| Backend | **Python 3.11, FastAPI, Uvicorn/Gunicorn, Pydantic v2** | Async, auto Swagger docs, Python ML ecosystem | Flask/Django |
| ORM / migrations | **SQLAlchemy 2.0 + Alembic** | Industry standard | Raw SQL |
| Database | **PostgreSQL 16** (local Docker; Supabase/Neon in cloud) | Relational + analytics | SQLite/Firebase |
| Object storage | Local disk (dev) / **Supabase Storage** (cloud) behind a `StorageService` interface | Free, S3-like | AWS S3 (card required) |
| Auth | JWT (PyJWT), bcrypt password hashing, RBAC | Stateless, standard | Sessions |
| Security extras | slowapi (rate limit), CORS whitelist, file validation | Matches Workflow.png | – |
| PDF | **ReportLab** + `qrcode` | Pure Python, Docker-friendly | WeasyPrint (system deps) |
| CV | **OpenCV (headless), NumPy, scikit-image, Pillow** | Standard | – |
| DL training | **PyTorch, torchvision, timm, segmentation-models-pytorch, albumentations** | Pretrained encoders, simple U-Net | TensorFlow |
| Classical ML | **scikit-learn, LightGBM / XGBoost** | Strong tabular baselines | – |
| Uncertainty | **MAPIE** (conformal prediction) | A few lines of code, statistically valid intervals | MC-Dropout (less principled) |
| Explainability | pytorch-grad-cam (training), NumPy CAM (serving), **SHAP** | Visual + feature-level | LIME |
| Tuning / tracking | Optuna (light), **MLflow** (local) or Weights & Biases (free) | Reproducible experiments | Spreadsheet only |
| Serving | **ONNX Runtime** (+ joblib for GBM) | Small, fast CPU inference | PyTorch in prod |
| Training compute | **Kaggle Notebooks (free GPU ~30 h/week)** + Google Colab | Free GPUs | Paid cloud |
| Annotation | **CVAT** or LabelMe | Polygon masks for extra data | – |
| Testing | pytest, httpx, pytest-cov · Vitest + React Testing Library · Playwright (E2E, should) · Locust (load) | Full pyramid | – |
| Code quality | ruff + black (Python), ESLint + Prettier (TS), pre-commit | Clean code | – |
| DevOps | Docker, Docker Compose, **GitHub Actions**, GitHub Projects (Kanban) | Standard | – |
| Hosting | **Vercel** (frontend), **Hugging Face Spaces (Docker)** or Render (backend), **Supabase** (DB + storage) | Free tiers | Heroku |
| Design / diagrams | Figma (wireframes), draw.io / Mermaid / PlantUML (UML) | – | – |

### 4.2 Development environment (every member)

- Python 3.11 (via `pyenv` or conda), Node.js 20 LTS, Docker Desktop / Docker Engine, Git, VS Code with Python, Pylance, ESLint and Prettier extensions.
- Pin **all** dependency versions in `requirements.txt` / `pyproject.toml` and `package-lock.json` in Week 1. Do not upgrade mid-project unless needed.
- Hardware: 8 GB RAM minimum (16 GB recommended). GPU work happens on Kaggle/Colab.

---

## 5. System Architecture

### 5.1 Logical architecture (layered)

```mermaid
flowchart TB
    subgraph Client["Client Layer - React PWA"]
        FW["Field Worker App<br/>(mobile-first)"]
        DB1["Supervisor/Admin Dashboard<br/>(desktop)"]
    end
    subgraph API["API Layer - FastAPI"]
        GW["Routers /api/v1<br/>JWT + RBAC + Rate Limit + CORS"]
        SVC["Service Layer<br/>Screening · Patient · Report · Analytics · Audit"]
    end
    subgraph ML["ML Engine (in-process)"]
        Q["Quality Gate"]
        S["Segmenter (U-Net ONNX)"]
        N["Colour Normaliser"]
        F["Featurizer"]
        P["Predictor (CNN ONNX + GBM)"]
        U["Conformal Interval + Abstain"]
        X["Explainer (CAM)"]
        SEV["WHO Severity Rules"]
    end
    subgraph Data["Data Layer"]
        PG[("PostgreSQL")]
        OS[("Object Storage<br/>images / masks / heatmaps / PDFs")]
        MR["Model Store<br/>(versioned ONNX + metadata)"]
    end
    FW --> GW
    DB1 --> GW
    GW --> SVC
    SVC --> Q --> S --> N --> F --> P --> U --> SEV
    P --> X
    SVC --> PG
    SVC --> OS
    MR --> S
    MR --> P
```

**Design principles**

1. **Single source of truth for image processing:** quality, colour-normalisation and feature code live in **one shared Python package** (`hemolens_core`). Both the training notebooks and the backend import it. This prevents **train–serve skew**, a classic real-world ML bug and a good viva talking point.
2. **Layered backend:** Router (HTTP only) → Service (business logic) → Repository/ORM (data). The ML engine is a plain Python module loaded **once at startup** (singleton), not once per request.
3. **Strategy pattern** for storage (`LocalStorage` / `SupabaseStorage`) and for predictors (`BaselinePredictor` / `HybridPredictor`). This lets us swap implementations through config.
4. **Model versioning:** every screening stores `model_version_id`, so results stay reproducible and auditable.

### 5.2 Deployment architecture

```mermaid
flowchart LR
    U["Browser / Installed PWA"] -->|HTTPS| V["Vercel<br/>React static build"]
    U -->|"HTTPS REST /api/v1"| H["Hugging Face Space / Render<br/>Docker: FastAPI + ONNX Runtime"]
    H --> SP[("Supabase Postgres")]
    H --> SS[("Supabase Storage bucket<br/>private, signed URLs")]
    GH["GitHub Actions CI"] -->|"build + test"| H
    GH --> V
```

Local development and the **primary viva demo** run on `docker compose up`, with services `frontend`, `backend`, `postgres` and optionally `adminer`. **Always keep a fully working local demo plus a recorded demo video**, because free cloud tiers sleep and college Wi-Fi is unreliable.

### 5.3 End-to-end screening sequence

```mermaid
sequenceDiagram
    actor W as ASHA Worker
    participant FE as React PWA
    participant BE as FastAPI
    participant ML as ML Engine
    participant DB as PostgreSQL
    participant ST as Storage
    W->>FE: Select patient, consent, capture eyelid photo
    FE->>FE: Basic checks (size, type), attach GPS
    FE->>BE: POST /api/v1/screenings (multipart + JWT)
    BE->>BE: Validate token, role, file (type/size), Pydantic metadata
    BE->>ML: run_pipeline(image, age, sex, pregnancy)
    ML->>ML: Quality gate
    alt quality fails
        ML-->>BE: rejected + reasons
        BE->>DB: save screening(status=REJECTED_QUALITY)
        BE-->>FE: 422 with retake tips
    else quality passes
        ML->>ML: Segment ROI, normalise colour, features, CNN
        ML->>ML: Predict Hb, conformal interval, abstain check, severity, CAM
        ML-->>BE: result object
        BE->>ST: save original, ROI, mask, heatmap
        BE->>DB: save screening(status=COMPLETED, model_version)
        BE-->>FE: 201 JSON result
    end
    FE-->>W: Hb, range, severity chip, heatmap, advice, PDF button
```

---

## 6. Datasets & Data Strategy

### 6.1 Candidate public datasets

| Dataset | Size | Population | Labels | Masks | Use in HemoLens |
|---|---|---|---|---|---|
| **Eyes-defy-anemia** (Dimauro et al.; Kaggle / IEEE DataPort) | 218 images (≈123 Italy, ≈95 India) | Adults | Hb (g/dL), age, sex (in xlsx) | **Yes**: `palpebral.png`, `forniceal.png`, `forniceal_palpebral.png` | **Primary**: segmentation training + Hb regression |
| **CP-AnemiC** (Ghana; Mendeley Data) | 710 images (≈424 anaemic / 286 non-anaemic) | Children 6–59 months | Hb (g/dL), age, sex, remarks | Verify (likely none / cropped) | **Secondary**: Hb regression, cross-population test |
| **ImageHB** (bdtd.github.io/ImageHB, cited in PPT) | Verify | Verify | Verify | Verify | Check availability and licence in Week 1 |
| Others found during the literature review (Kaggle "conjunctiva anemia", Mendeley "eyelid/palm/fingernail" datasets) | – | – | Must have **numeric Hb** | – | Only if they have lab Hb labels and a clear licence |

**Week-1 dataset audit checklist** (record results in `docs/dataset_audit.md`):

- [ ] Download and checksum every dataset. Note **licence** (CC BY 4.0 etc.) and **citation requirement**.
- [ ] Confirm the Hb column, its units (g/dL) and missing values.
- [ ] Check whether there are multiple images per patient. This decides the grouping key.
- [ ] Note acquisition protocol (device, lighting, special attachment). Eyes-defy-anemia used a **macro attachment with controlled LED light**, which is a major domain-shift factor versus normal phone photos.
- [ ] Count images per Hb range and per sex/age group.
- [ ] Look at 30 random images per dataset by eye and note artefacts.

### 6.2 Unified manifest schema

All datasets are converted by `build_manifest.py` into a single `manifest.csv` (or parquet):

| Column | Type | Example | Notes |
|---|---|---|---|
| `sample_id` | str | `EDA_IT_017` | Unique |
| `patient_id` | str | `EDA_IT_P017` | **Grouping key for splits** |
| `source` | cat | `eyes_defy_anemia` / `cp_anemic` | |
| `country` | cat | `IT` / `IN` / `GH` | Cross-population analysis |
| `image_path` | str | `raw/eda/Italy/17/17.jpg` | Relative path |
| `mask_path` | str/null | `raw/eda/Italy/17/palpebral.png` | Null if no mask |
| `hb` | float | 11.8 | Target (g/dL) |
| `age_years` | float | 34 / 1.5 | Children as decimal years |
| `sex` | cat | `F` / `M` / `U` | |
| `is_pregnant` | bool/null | null | Usually unknown in public data |
| `anemic_who` | bool | computed | From WHO thresholds (§7.10) |
| `severity_who` | cat | `mild` | Computed |
| `width`, `height` | int | | |
| `split` | cat | `train` / `val` / `test` | Fixed once, saved |
| `fold` | int | 0–4 | For CV |

### 6.3 Exploratory Data Analysis (EDA) deliverables

Notebook `01_eda.ipynb` must produce figures for the report:

1. Hb histogram per dataset, with WHO cut-off lines.
2. Anaemic vs non-anaemic count per dataset and per sex/age group.
3. Image resolution distribution.
4. Mean ROI colour (L\*, a\*, b\*) per dataset, which shows the **domain shift** visually.
5. Scatter: mean a\* (redness) of ROI vs Hb, with Pearson r. This is the first sanity check that the signal exists.
6. A sample grid: image, mask, overlay.

### 6.4 Splitting protocol (critical)

1. **Lock a test set on Day 1 of modelling**: 15–20% of patients, **stratified by Hb bins** (e.g. <8, 8–10, 10–12, ≥12) and by source, and **grouped by `patient_id`**. Save `split` in the manifest and commit the manifest (not the images) to git.
2. Remaining data: **5-fold `StratifiedGroupKFold`** for model selection and tuning.
3. The test set is evaluated **once**, in Week 7 (model freeze). Touching it earlier invalidates the results.
4. Fix and record all random seeds (`numpy`, `random`, `torch`, `sklearn`).

### 6.5 Data-leakage rules (pin these on the wall)

- ❌ Never augment **before** splitting.
- ❌ Never put images of the same patient in both train and test.
- ❌ Never fit scalers, feature selection or PCA on the full dataset. Fit them inside the CV fold (use `sklearn.Pipeline`).
- ❌ Never tune hyperparameters on the test set.
- ❌ Never apply **colour/hue augmentation** for the Hb regressor. Colour **is** the label signal: changing hue changes the "true" Hb. Use **only geometric augmentation** (flip, small rotation, scale, crop) for regression. Mild brightness jitter is allowed only if colour normalisation runs afterwards. Colour augmentation **is fine for segmentation**.

### 6.6 Additional annotation (Week 4)

If the U-Net trained on Eyes-defy-anemia masks performs poorly on CP-AnemiC images (likely, because of domain shift):

- Annotate **50–100 CP-AnemiC images** with polygon masks in CVAT (split among 4 members, ~20 each, ~2–3 hours total).
- Fine-tune the U-Net on the combined data. Report Dice before and after fine-tuning. This makes a nice **domain-adaptation result**.

### 6.7 Ethics of data

- Use datasets strictly under their licences. Cite them in the report and in the app's "About" page.
- No personal identifiers exist in these datasets. Keep it that way.
- Raw data is **never committed to GitHub** (`.gitignore` the `ml/data/` folder). Share it via the team Google Drive.

---

## 7. ML / CV Pipeline: Detailed Design

### 7.0 Pipeline overview

```mermaid
flowchart LR
    I["Input image"] --> P0["Decode + EXIF orientation fix<br/>strip EXIF GPS + resize long side 1024"]
    P0 --> Q["7.1 Quality Gate"]
    Q -->|fail| R["Reject + tips"]
    Q -->|pass| S["7.2 U-Net Segmentation"]
    S --> SQ["ROI checks:<br/>area, confidence, connectivity"]
    SQ -->|fail| R
    SQ -->|pass| C["7.3 Colour Normalisation"]
    C --> F1["7.4 Hand-crafted features"]
    C --> F2["Masked ROI crop 224x224"]
    F2 --> CNN["CNN backbone"]
    CNN --> EMB["Embedding"]
    CNN --> CAM["7.9 CAM heatmap"]
    F1 --> H["7.5 Hybrid regressor"]
    EMB --> H
    M["Age, sex"] --> H
    H --> U["7.8 Conformal interval + abstain"]
    U --> SEV["7.10 WHO severity"]
```

### 7.1 Quality gate

Implemented as pure functions in `hemolens_core/quality.py`. Each returns `(score, passed, message)`.

| Check | Method | Initial threshold (calibrate in Week 3) | User message |
|---|---|---|---|
| File validity | MIME sniffing + Pillow decode; allow JPEG/PNG/HEIC→JPEG only; ≤ 10 MB | – | "Unsupported file" |
| Resolution | Short side ≥ 480 px | 480 | "Image too small, move closer" |
| Blur | Variance of Laplacian on grayscale (on ROI after segmentation as well) | e.g. < 60 → blurry | "Image is blurry, hold steady" |
| Exposure | Mean & percentiles of L channel; % of pixels < 5 or > 250 | mean L ∉ [60, 200] or clipped > 15% | "Too dark / too bright" |
| Glare | % of pixels with V > 240 and S < 30 (specular) inside ROI | > 8% | "Avoid flash / direct light reflection" |
| Colour cast | Gray-world deviation (ratio of channel means) | large deviation | "Use natural daylight / white light" |
| ROI present | U-Net mask area / image area; mean mask probability | area < 2% or mean prob < 0.6 | "Pull lower eyelid down further" |
| ROI integrity | Largest connected component ≥ 80% of mask | – | "Eyelid not clearly visible" |

**How to calibrate thresholds:** generate **synthetic degraded copies** of good dataset images (Gaussian blur σ = 1–5, gamma darkening/brightening, added specular blobs, JPEG quality 10). Then choose thresholds that maximise rejection of degraded images while keeping ≥ 95% of the originals. Report this as a small experiment with a table and an ROC curve. Cheap to do, and it looks very professional.

### 7.2 ROI segmentation

**A. Classical baseline (Week 2, `segmentation/classical.py`)**

1. Convert to LAB, then CLAHE on L.
2. Threshold on the **a\*** channel (the conjunctiva is red/pink compared with skin and sclera) using Otsu's method within the lower half of the eye region.
3. Morphological open/close, keep the largest contour, fill holes.
4. Evaluate Dice against the ground-truth masks. Expected to be mediocre (~0.5–0.7). That is fine, because it is the baseline.

**B. U-Net (primary, Weeks 3–4, `segmentation/unet.py`)**

| Setting | Value |
|---|---|
| Library | `segmentation_models_pytorch` |
| Architecture | U-Net, encoder **ResNet-34** or **MobileNetV2** (ImageNet pretrained) |
| Input | 384 × 384 (or 320), RGB, ImageNet normalisation |
| Target | Binary palpebral mask (try `forniceal_palpebral` as an ablation) |
| Loss | Dice loss + BCE (0.5/0.5) |
| Optimiser | AdamW, lr 3e-4, cosine schedule, 60–100 epochs, early stopping on val Dice |
| Augmentation (albumentations) | HorizontalFlip, ShiftScaleRotate(±15°), RandomBrightnessContrast, HueSaturationValue (OK here), GaussNoise, MotionBlur, CLAHE |
| Metrics | Dice, IoU, pixel accuracy, Hausdorff (optional) |
| Post-processing | Threshold 0.5, largest connected component, hole filling |
| Export | ONNX (opset 17), dynamic batch = 1 |

**C. Manual fallback (UI):** if automatic segmentation fails the ROI checks, the user can draw a rectangle/polygon on the image (react canvas). The backend then uses that ROI. The screening is flagged `roi_source = manual`.

**Deliverable:** a comparison table of Classical vs U-Net-MobileNetV2 vs U-Net-ResNet34 (Dice, IoU, inference ms on CPU), plus a visual grid of good and failure cases.

### 7.3 Colour normalisation

Colour is the core signal, so we compare a few methods in an **ablation**:

1. **None** (raw RGB), as reference.
2. **Gray-world white balance**, computed on the **whole image** or on **sclera/skin** pixels (non-ROI region) to estimate the illuminant.
3. **Shades-of-Gray** (Minkowski p = 6). Usually more robust than gray-world.
4. **CLAHE on the L channel only** (in LAB). This helps texture features, but be careful with colour features.

Pick the method with the best CV MAE. **The same function must run in training and serving** (shared `hemolens_core`).

> Future scope: a **printed colour-reference card** in the frame enables true colour calibration (mention in report).

### 7.4 Hand-crafted features (~80–120 features)

Computed **only on ROI pixels** (mask = 1), after normalisation. `features/color_features.py`, `features/texture_features.py`.

| Group | Features |
|---|---|
| RGB statistics | mean, median, std, p10, p25, p75, p90 of R, G, B |
| HSV statistics | same stats for H, S, V |
| LAB statistics | same stats for L\*, a\*, b\* (perceptually uniform, key for pallor) |
| YCrCb | mean/std of Cr, Cb (Cr relates to redness) |
| Ratios / indices | R/G, R/B, R/(R+G+B), G/(R+G+B), **Erythema Index** = log(R) − log(G) (mean, std), a\*/L\* |
| High Hue Ratio (HHR) | fraction of ROI pixels whose hue lies in the "red" band (Collings et al. 2016) |
| Contrast to reference | ROI mean a\* − sclera/forniceal mean a\* (pallor relative to the eye) |
| Texture (GLCM) | contrast, dissimilarity, homogeneity, energy, correlation, ASM at 4 angles, 2 distances (on the G channel and on a\*) |
| Texture (LBP) | uniform LBP histogram (P = 8, R = 1) on G channel, 10 bins |
| Vessel proxy | Frangi/vesselness filter response mean and area fraction on the G channel (blood-vessel density) |
| Entropy | Shannon entropy of the a\* channel |
| Metadata | age, sex (one-hot). Used as model input, with an ablation without them |

**Feature analysis outputs:** a Pearson/Spearman correlation heatmap with Hb, mutual information ranking, and SHAP summary plots. Select features by correlation filtering (drop |r| > 0.95 duplicates) and model-based importance **inside the CV folds**.

### 7.5 Models

**Level 0: sanity baselines**
- `DummyRegressor(mean)`: every model must beat this (it shows the signal exists).
- Linear regression on mean a\* only (the "single-feature" baseline).

**Level 1: classical ML on hand-crafted features** (`models/baselines.py`)
- Ridge / Lasso, SVR (RBF), Random Forest, **LightGBM / XGBoost**, KNN (optional).
- Wrap in a `sklearn.Pipeline` (StandardScaler → selector → model). Tune with Optuna (≤ 50 trials) or a small grid search under grouped CV.

**Level 2: deep learning on masked ROI crops** (`models/cnn.py`)
- Input: ROI bounding-box crop, non-ROI pixels set to the mean (or a 4th mask channel), resized to 224 × 224.
- Backbones (timm, ImageNet pretrained): **MobileNetV3-Large**, **EfficientNet-B0**, **ResNet-50**.
- Head: `GlobalAvgPool → Dropout(0.3) → Linear(1)`. Keep it **linear** so that CAM is exact and ONNX-friendly (D8).
- Optional multi-task head: `Linear(1)` for Hb plus `Linear(1)` for anaemia logit; loss = Huber(Hb) + 0.5·BCE(anaemic).
- Loss: **Huber / SmoothL1** (robust to outliers), with targets standardised.
- Training: stage 1 freezes the backbone (5 epochs, lr 1e-3), stage 2 unfreezes it (lr 1e-4, cosine, 30–50 epochs), AdamW, weight decay 1e-4, early stopping on val MAE, batch 16–32, mixed precision on GPU.
- Augmentation: **geometric only** (see §6.5).
- Test-Time Augmentation (flip): average of 2 predictions (cheap gain).

**Level 3: hybrid / fusion (expected best, `models/hybrid.py`)**
- Extract the CNN penultimate embedding (e.g. 960/1280-d), reduce it with PCA (fit inside the fold) to 16–32 dims, concatenate with the hand-crafted features + age/sex, and train LightGBM.
- Or a **simple weighted ensemble**: `ŷ = w·ŷ_CNN + (1 − w)·ŷ_GBM`, with w chosen on validation folds.

**Classification output:** anaemia probability either (a) from the multi-task head / a separate LightGBM classifier, or (b) derived from the regression distribution `P(Hb < threshold)` using the conformal residual distribution. Option (b) is elegant and consistent. Report both if time permits.

### 7.6 Training & experiment protocol

1. Every experiment is logged in **MLflow** (params, metrics per fold, artefacts) **and** summarised in `docs/experiments.md` (ID, date, owner, change, CV MAE ± std, notes).
2. The **config-driven** approach (`ml/configs/*.yaml`) means no hard-coded hyperparameters in notebooks.
3. Notebooks are for exploration only. Reusable logic moves into `ml/src/hemolens_core` or `hemolens_ml` (importable, tested).
4. Report **mean ± std across 5 folds**, not a single lucky split.
5. Seeds are fixed. GPU nondeterminism is acknowledged.

### 7.7 Evaluation (what goes in the report)

**Regression metrics**
- MAE, RMSE, R², Pearson r (with 95% CI by bootstrap).
- **Bland–Altman plot**: mean bias and 95% limits of agreement (bias ± 1.96·SD). This is the *clinical-agreement standard* and is rarely seen in student projects.
- Predicted-vs-actual scatter with the identity line and WHO threshold lines.
- Error by Hb range (models usually over-predict low Hb and under-predict high Hb, i.e. regression to the mean). Discuss this.

**Screening (classification) metrics** at the WHO threshold
- Sensitivity (recall for anaemic), Specificity, PPV, NPV, F1, ROC-AUC, PR-AUC, confusion matrix.
- **Operating point:** for screening, prefer **high sensitivity** (missing an anaemic patient is worse than a false referral). Report specificity at 85–90% sensitivity.
- Severity 4-class confusion matrix (Normal/Mild/Moderate/Severe), with quadratic weighted kappa.

**Uncertainty metrics**
- Empirical coverage of the 90% interval, and average interval width.
- **Selective prediction curve:** MAE versus % of cases kept as the abstention threshold varies. Shows that "abstaining improves reliability".

**Generalisation / fairness**
- **Cross-population tests:** train on Italy → test on India; train on adults → test on children (expect a drop, then discuss domain shift).
- Subgroup metrics by sex, age group and source.

**Ablation studies (one table)**

| Ablation | Variants |
|---|---|
| ROI | full image vs classical ROI vs U-Net ROI |
| Colour normalisation | none vs gray-world vs shades-of-gray |
| Features | colour only vs colour + texture vs + metadata |
| Model family | Ridge vs RF vs LightGBM vs CNN vs Hybrid |
| Backbone | MobileNetV3 vs EfficientNet-B0 vs ResNet-50 (MAE, params, CPU latency) |
| Mask type | palpebral vs palpebral + forniceal |

### 7.8 Uncertainty & abstention

- Use **split conformal regression** (MAPIE `MapieRegressor` with `method="plus"` / CV+), or **Conformalized Quantile Regression** with LightGBM quantile models, giving a 90% interval `[lo, hi]`.
- For **calibration**, reserve a calibration fold (from the training portion), never the test set.
- **Abstention policy** (configurable):
  - Quality check failed → `status = REJECTED_QUALITY` (no Hb shown).
  - Interval width > W_max (e.g. 4 g/dL) → `status = LOW_CONFIDENCE`. Show "Cannot estimate reliably, please retake under better light or refer for a blood test".
  - Interval straddles the anaemia threshold → show "Borderline: confirmatory test recommended".
- UI language: *"Estimated Hb: 11.4 g/dL (likely range 10.3–12.5)"*.

### 7.9 Explainability

- **CAM heatmap (serving):** with the GAP → Linear head, `CAM(x,y) = Σ_k w_k · A_k(x,y)`. Here `A` is the last conv feature map, exported as a 2nd ONNX output, and `w` comes from the linear head weights (stored in the model metadata JSON). Upsample, ReLU, normalise, overlay with the JET colormap. This is mathematically equal to Grad-CAM for this head and needs **no PyTorch** at runtime.
- **Grad-CAM (training analysis):** pytorch-grad-cam on validation images, to show qualitative "where does the model look", including failure cases.
- **SHAP (tabular model):** global summary plot (report) plus per-prediction top-5 contributing features. These can be shown in the "Details" section of the result screen, e.g. *"Lower redness (a\*) decreased the estimate"*.

### 7.10 WHO anaemia severity logic (`hemolens_core/severity.py`)

Thresholds live in a **YAML config**, not hard-coded, and are covered by **table-driven unit tests**. Values below follow the WHO 2024 guideline on haemoglobin cut-offs (**verify against the official WHO document before finalising**; the older WHO 2011 values differ slightly for young children and pregnancy).

| Group | No anaemia (g/dL) | Mild | Moderate | Severe |
|---|---|---|---|---|
| Children 6–23 months | ≥ 10.5 | 9.5–10.4 | 7.0–9.4 | < 7.0 |
| Children 24–59 months | ≥ 11.0 | 10.0–10.9 | 7.0–9.9 | < 7.0 |
| Children 5–11 years | ≥ 11.5 | 11.0–11.4 | 8.0–10.9 | < 8.0 |
| Adolescents 12–14 years | ≥ 12.0 | 11.0–11.9 | 8.0–10.9 | < 8.0 |
| Non-pregnant women ≥ 15 years | ≥ 12.0 | 11.0–11.9 | 8.0–10.9 | < 8.0 |
| Pregnant women (1st & 3rd trimester) | ≥ 11.0 | 10.0–10.9 | 7.0–9.9 | < 7.0 |
| Pregnant women (2nd trimester) | ≥ 10.5 | 9.5–10.4 | 7.0–9.4 | < 7.0 |
| Men ≥ 15 years | ≥ 13.0 | 11.0–12.9 | 8.0–10.9 | < 8.0 |

Function signature: `classify(hb: float, age_years: float, sex: str, pregnant: bool | None, trimester: int | None) -> SeverityResult(level, threshold_used, group_label)`.

> The severity always comes from the **point estimate**. The UI additionally shows whether the interval crosses the threshold (borderline flag).

### 7.11 Model packaging & serving

- `export/to_onnx.py` exports the U-Net and the CNN to ONNX. Then run a **parity test**: PyTorch output vs ONNX Runtime output on 20 images, max abs diff < 1e-3.
- `export/package_model.py` creates `model_store/hemolens-v{MAJOR.MINOR.PATCH}/` containing:
  - `segmenter.onnx`, `regressor_cnn.onnx`, `gbm.joblib`, `pca.joblib`, `scaler.joblib`, `conformal.joblib`
  - `metadata.json`: version, training date, dataset hash, feature list, normalisation method, CAM weights, CV metrics, test metrics, thresholds, git commit
  - `MODEL_CARD.md`: intended use, data, metrics, limitations, ethical considerations (Mitchell et al. format)
- The backend loads the active version (from env `MODEL_VERSION` or DB `model_versions.is_active`) **once at startup**.
- Inference budget on CPU: decode + quality 100 ms, U-Net 300–600 ms, CNN 100–200 ms, features 200 ms, GBM < 10 ms, CAM 50 ms, total ~1–1.5 s.

### 7.12 Expected ML deliverables checklist

- [ ] `manifest.csv` with locked splits
- [ ] EDA notebook + figures
- [ ] Quality-gate calibration experiment
- [ ] Segmentation comparison table + visuals
- [ ] Feature correlation / SHAP analysis
- [ ] Model comparison table (≥ 6 models) with CV mean ± std
- [ ] Ablation table
- [ ] Final locked-test evaluation: regression + screening + Bland–Altman + coverage
- [ ] Cross-population results
- [ ] Packaged model + model card

---

## 8. Backend Design (FastAPI)

### 8.1 Folder structure

```
backend/
├── app/
│   ├── main.py                  # create_app(), middleware, router include, startup (load models)
│   ├── core/
│   │   ├── config.py            # pydantic-settings: DB_URL, JWT_SECRET, STORAGE_BACKEND, MODEL_VERSION, CORS_ORIGINS
│   │   ├── security.py          # hash/verify password, create/decode JWT
│   │   ├── deps.py              # get_db, get_current_user, require_role(...)
│   │   ├── logging.py           # structured JSON logs, request-id
│   │   └── errors.py            # custom exceptions + handlers
│   ├── db/
│   │   ├── base.py, session.py
│   │   └── models/              # user.py, facility.py, patient.py, screening.py, image.py, review.py, model_version.py, audit_log.py
│   ├── schemas/                 # Pydantic request/response models
│   ├── api/v1/routers/          # auth.py, users.py, patients.py, screenings.py, reviews.py, analytics.py, models.py, health.py
│   ├── services/                # screening_service.py, patient_service.py, report_service.py,
│   │                            # storage_service.py (Local/Supabase), analytics_service.py, audit_service.py
│   ├── ml_engine/               # pipeline.py (orchestrator), registry.py (load model store), cam.py
│   │                            # imports hemolens_core for quality/colour/features/severity
│   └── assets/                  # report logo, fonts, diet_advice.yaml
├── alembic/                     # migrations
├── scripts/                     # seed_demo_data.py, create_admin.py
├── tests/                       # unit/, integration/, fixtures/ (sample images)
├── Dockerfile
└── pyproject.toml
```

### 8.2 Database schema (ER)

```mermaid
erDiagram
    FACILITY ||--o{ USER : employs
    FACILITY ||--o{ PATIENT : registers
    USER ||--o{ PATIENT : created_by
    USER ||--o{ SCREENING : performs
    PATIENT ||--o{ SCREENING : has
    SCREENING ||--|| IMAGE_SET : uses
    SCREENING ||--o{ REVIEW : receives
    USER ||--o{ REVIEW : writes
    MODEL_VERSION ||--o{ SCREENING : produced
    USER ||--o{ AUDIT_LOG : triggers

    FACILITY {
        uuid id PK
        string name
        string block
        string district
        string state
        float lat
        float lon
    }
    USER {
        uuid id PK
        string full_name
        string phone UK
        string email UK
        string password_hash
        enum role "asha|supervisor|admin"
        uuid facility_id FK
        bool is_active
        timestamptz created_at
    }
    PATIENT {
        uuid id PK
        string patient_code UK
        string display_name "optional, minimal PII"
        float age_years
        enum sex "F|M|O"
        bool is_pregnant
        int trimester
        string village
        uuid facility_id FK
        uuid created_by FK
        timestamptz consent_at
        timestamptz created_at
    }
    SCREENING {
        uuid id PK
        uuid patient_id FK
        uuid performed_by FK
        uuid image_set_id FK
        uuid model_version_id FK
        enum status "completed|rejected_quality|low_confidence|failed"
        float hb_pred
        float hb_low
        float hb_high
        float anemia_prob
        enum severity "normal|mild|moderate|severe|unknown"
        float threshold_used
        bool borderline
        enum roi_source "auto|manual"
        jsonb quality
        jsonb top_features
        float lat
        float lon
        string report_key
        int latency_ms
        timestamptz captured_at
        timestamptz created_at
    }
    IMAGE_SET {
        uuid id PK
        string original_key
        string roi_key
        string mask_key
        string heatmap_key
        string sha256
        int width
        int height
    }
    REVIEW {
        uuid id PK
        uuid screening_id FK
        uuid reviewer_id FK
        float lab_hb "optional ground truth"
        enum decision "agree|disagree|refer"
        text remark
        timestamptz created_at
    }
    MODEL_VERSION {
        uuid id PK
        string version UK
        jsonb metrics
        jsonb metadata
        bool is_active
        timestamptz created_at
    }
    AUDIT_LOG {
        bigint id PK
        uuid user_id FK
        string action
        string entity
        string entity_id
        string ip
        timestamptz created_at
    }
```

**Indexes:** `screening(patient_id, created_at)`, `screening(created_at)`, `screening(severity)`, `patient(patient_code)`, `patient(facility_id)`. Optional: PostGIS is overkill, so plain lat/lon with B-tree indexes and aggregation in SQL is enough.

**Why `REVIEW.lab_hb` matters:** when a supervisor enters the real lab Hb later, the system builds a **feedback dataset** for future retraining (an MLOps loop) and lets us show **"real-world agreement"** statistics on the dashboard. This is a strong Major-project talking point.

### 8.3 REST API specification (`/api/v1`)

| Method | Endpoint | Role | Description |
|---|---|---|---|
| POST | `/auth/login` | public | phone/email + password → access token (15 min) + refresh token (7 days) |
| POST | `/auth/refresh` | public | new access token |
| POST | `/auth/logout` | any | revoke refresh token |
| GET | `/auth/me` | any | current user profile |
| GET/POST | `/users` | admin | list / create users |
| PATCH | `/users/{id}` | admin | update role / deactivate |
| GET | `/facilities` · POST | admin | manage facilities |
| GET | `/patients?search=&page=&size=` | asha (own facility), supervisor, admin | paginated search |
| POST | `/patients` | asha+ | create patient (consent required) |
| GET/PATCH | `/patients/{id}` | asha+ | detail / update |
| GET | `/patients/{id}/screenings` | asha+ | Hb history (for the trend chart) |
| POST | `/quality/check` | asha+ | **pre-check only** (no save) for the quick retake loop |
| POST | `/screenings` | asha+ | multipart: `image`, `patient_id`, `lat`, `lon`, `captured_at`, optional `manual_roi` → full result |
| GET | `/screenings?from=&to=&severity=&facility=&status=` | supervisor+ | filtered list |
| GET | `/screenings/{id}` | asha (own) / supervisor+ | detail |
| GET | `/screenings/{id}/report.pdf` | asha+ | generate/download PDF |
| GET | `/screenings/{id}/images/{kind}` | asha+ | signed URL / stream (original, roi, heatmap) |
| POST | `/screenings/{id}/reviews` | supervisor+ | add review / lab Hb |
| GET | `/analytics/summary` | supervisor+ | totals, % anaemic, severity counts, average Hb |
| GET | `/analytics/trends?interval=week` | supervisor+ | time series |
| GET | `/analytics/geo?level=village` | supervisor+ | aggregated points for the heatmap (**min group size 5** for privacy) |
| GET | `/analytics/model-agreement` | supervisor+ | MAE/bias of predictions vs entered lab Hb |
| GET | `/models/active` · GET `/models` | any / admin | model version + metrics (transparency page) |
| GET | `/health` · `/ready` | public | liveness / readiness (DB + model loaded) |

**Sample `POST /screenings` response (201)** (extends the JSON in Workflow.png):

```json
{
  "screening_id": "6f1c…",
  "status": "completed",
  "hb_estimate": 11.4,
  "hb_interval": { "low": 10.3, "high": 12.5, "confidence": 0.90 },
  "anemia_probability": 0.68,
  "severity": { "level": "mild", "threshold_used": 12.0, "group": "Non-pregnant woman (≥15 y)", "borderline": true },
  "quality": { "passed": true, "blur": 142.3, "brightness": 118.0, "glare_ratio": 0.02, "roi_coverage": 0.07, "warnings": [] },
  "explanation": { "top_features": [ { "name": "lab_a_mean", "effect": "-0.6" } ] },
  "images": { "roi_url": "…", "heatmap_url": "…" },
  "report_pdf_url": "/api/v1/screenings/6f1c…/report.pdf",
  "model_version": "hemolens-v1.0.0",
  "latency_ms": 1240,
  "disclaimer": "Screening estimate only. Not a diagnosis. Confirm with a laboratory blood test."
}
```

**Error format (consistent across the API):** `{ "error": { "code": "QUALITY_REJECTED", "message": "...", "details": {...}, "request_id": "..." } }`, with HTTP status 400/401/403/404/413/415/422/429/500.

### 8.4 Security checklist

- [ ] Passwords hashed with **bcrypt** (cost 12). Never logged.
- [ ] JWT signed with HS256, secret from env (≥ 32 random bytes). Short-lived access token plus a refresh token stored hashed in the DB (revocable).
- [ ] **RBAC** dependency `require_role("supervisor")`. ASHA users can access only patients of their own facility (object-level check, which prevents IDOR).
- [ ] Rate limiting (slowapi): login 5/min/IP, screenings 30/min/user.
- [ ] CORS restricted to the frontend origin(s).
- [ ] Upload validation: magic-byte check, max 10 MB, re-encode the image (removes malicious payloads), **strip EXIF** (removes embedded GPS/device info).
- [ ] Storage bucket is **private**. Images are served through short-lived signed URLs.
- [ ] SQL injection is prevented by the ORM (no string-formatted SQL).
- [ ] Secrets only in `.env` (never committed). Commit `.env.example`.
- [ ] HTTPS everywhere in the cloud (Vercel/HF/Render provide it).
- [ ] Audit log for login, patient create, screening create, review, user changes.
- [ ] Dependency scan: `pip-audit`, `npm audit` in CI.
- [ ] OWASP Top-10 self-review recorded in the report (table: risk, mitigation).

### 8.5 Cross-cutting concerns

- **Config:** `pydantic-settings`, 12-factor style (all config via env vars).
- **Logging:** JSON logs with `request_id`, user id, endpoint, latency, model version. **No PII or images in logs.**
- **Background tasks:** FastAPI `BackgroundTasks` for PDF generation and thumbnail creation. (Celery + Redis is overkill and goes in future scope.)
- **Pagination:** `page` & `size` (max 100), response `{items, total, page, size}`.
- **API docs:** auto-generated Swagger at `/docs`. Add descriptions and examples to schemas, because examiners like seeing this.
- **Health check:** `/ready` returns 503 until the models are loaded.

---

## 9. Frontend Design (React PWA + Dashboard)

### 9.1 Folder structure

```
frontend/src/
├── api/            # axios instance (JWT interceptor + refresh), endpoint functions
├── app/            # App.tsx, router.tsx, providers (QueryClient, Theme, Auth, i18n)
├── components/     # common: AppShell, ProtectedRoute, RoleGate, SeverityChip, HbGauge, ImageWithOverlay, EmptyState, ErrorBoundary
├── features/
│   ├── auth/       # LoginPage
│   ├── patients/   # PatientList, PatientForm, PatientDetail (Hb trend chart)
│   ├── screening/  # NewScreeningWizard, CameraCapture, CaptureGuide, ManualRoiEditor, ResultView
│   ├── dashboard/  # KpiCards, SeverityPie, TrendLine, FacilityBar, GeoHeatmap, ScreeningsTable
│   ├── reviews/    # ReviewQueue, ReviewDialog
│   └── admin/      # Users, Facilities, ModelInfo, AuditLogs
├── hooks/          # useGeolocation, useCamera, useOnlineStatus
├── i18n/           # en.json, hi.json (could)
├── theme/          # MUI theme (medical blue/teal, accessible contrast)
└── utils/          # formatters, severity colours, constants
```

### 9.2 User roles & screens

| Role | Device | Screens |
|---|---|---|
| **ASHA / Field worker** | Phone (PWA) | Login → Home (today's count, recent screenings, sync status) → Patients (search/add) → **New Screening Wizard** → Result → Patient history |
| **Supervisor / Doctor** | Laptop | Dashboard (KPIs, charts, GIS heatmap) → Screenings table (filters, export CSV) → **Review queue** (severe, borderline, low-confidence) → Patient detail |
| **Admin** | Laptop | Users & facilities management → Model info (version, metrics, model card) → Audit logs |

### 9.3 New Screening Wizard (the core UX)

```mermaid
stateDiagram-v2
    [*] --> SelectPatient
    SelectPatient --> Consent
    Consent --> CaptureGuide
    CaptureGuide --> Camera
    Camera --> Preview
    Preview --> Camera: Retake
    Preview --> Uploading: Submit
    Uploading --> QualityRejected: 422 quality
    QualityRejected --> Camera: Retake with tips
    Uploading --> ManualROI: ROI not found
    ManualROI --> Uploading
    Uploading --> Result: 201
    Result --> [*]
```

**Capture guide (illustrated, 4 steps):** (1) good natural or white light, no flash; (2) gently pull the lower eyelid down; (3) hold the phone 10–15 cm away and keep the inner eyelid inside the on-screen oval; (4) keep it steady and tap capture.

**Camera:** `getUserMedia({ video: { facingMode: "environment" } })` with an **SVG oval overlay**. Fallback: `<input type="file" accept="image/*" capture="environment">`. Capture at full resolution; downscale on the client to a 1600 px long side before upload.

**Result screen components:**
- Big **Hb value + range bar** (a horizontal gauge with the WHO threshold marker).
- **Severity chip** (green/yellow/orange/red) plus the WHO group used.
- "Borderline" / "Low confidence" banners where applicable.
- Tabs: *Original* | *ROI* | *Heatmap* (overlay slider).
- "Why this result?": top SHAP features in plain language.
- Advice box (static content by severity) plus a **referral recommendation** for moderate/severe.
- Buttons: Download PDF, New screening, View patient history.
- **Permanent disclaimer** footer.

### 9.4 Dashboard

- **KPI cards:** total screenings, % anaemic, severe cases (last 30 days), average Hb, rejection rate (quality), model agreement (MAE vs lab Hb, if reviews exist).
- **Charts (Recharts):** severity distribution (donut), weekly screenings and % anaemic (line), anaemia by facility/village (bar), Hb distribution (histogram) by sex/age group.
- **GIS heatmap (react-leaflet + leaflet.heat):** points weighted by severity, aggregated per village with a minimum group size, plus a toggle between heatmap and cluster markers. **Seed with clearly labelled synthetic demo data** across Indore-district villages for the presentation.
- **Screenings table (MUI DataGrid):** server-side pagination, filters (date, severity, facility, status), CSV export.
- **Review queue:** auto-populated with severe, borderline and low-confidence cases. The supervisor adds lab Hb or a remark.

### 9.5 PWA & offline (should/could)

- `vite-plugin-pwa`: manifest (name, icons, theme colour), service worker caching the app shell, so it is installable on Android ("Add to Home Screen").
- *Could:* an **offline queue**. If offline, store the captured image + metadata in IndexedDB (`idb-keyval`/Dexie) and auto-sync when `online` fires. The UI shows a "Pending sync (2)" badge. Results appear after sync. This is very relevant to rural ASHA usage.

### 9.6 UI/UX quality bar

- Mobile-first, large tap targets (≥ 48 px), works on 360 px wide screens.
- Accessible colours (WCAG AA contrast). Never use colour alone for severity; always add a text label.
- Loading skeletons, empty states, friendly error messages (map backend error codes to messages).
- Figma wireframes approved by the guide before coding (Week 1–2).

---

## 10. PDF Health Report Module

Generated by `report_service.py` (ReportLab) on demand and cached in storage.

**Layout (A4, one page):**
1. Header: HemoLens logo, "Anaemia Screening Report (Screening Support Only)", report ID, date/time.
2. Patient block: patient code, age, sex, pregnancy status, village/facility, screened by (ASHA name).
3. Result block: estimated Hb + 90% range, severity (WHO group & threshold), borderline/low-confidence note, anaemia probability.
4. Images: ROI crop and heatmap thumbnails.
5. Quality summary: passed checks.
6. Advice (from `diet_advice.yaml`, curated from public-health material such as Anaemia Mukt Bharat): iron-rich foods (green leafy vegetables, jaggery, legumes, dates…), vitamin C pairing, avoiding tea/coffee with meals, IFA supplementation **as advised by a health worker**, deworming note, plus referral instructions for moderate/severe.
7. History mini-table: last 5 Hb estimates for this patient.
8. Footer: model version, **disclaimer**, *could:* QR code linking to `/verify/{report_id}`.

---

## 11. Privacy, Ethics & Medical Safety

| Concern | Measure |
|---|---|
| Medical misuse | Persistent disclaimer; "estimate" wording; intervals; abstention; referral advice; WON'T-scope statement; model card with limitations |
| Consent | Mandatory consent checkbox + timestamp before capture (`patient.consent_at`) |
| Data minimisation (DPDP Act 2023 spirit) | Patient code instead of name (name optional); no Aadhaar/phone of patient; EXIF stripped; geo analytics aggregated (min group size 5) |
| Access control | RBAC + facility scoping + audit logs |
| Data at rest / in transit | HTTPS; private bucket; signed URLs; DB credentials in env |
| Retention | Configurable image retention (e.g. delete originals after N days, keep ROI) as a documented policy |
| Bias & fairness | Subgroup metrics (sex, age, population); discuss skin-tone/population limitations; datasets from Italy, India and Ghana add some diversity but are not representative of all populations |
| Dataset ethics | Use only under licence, with citations; no scraping of medical images |
| Demo data | Synthetic records clearly labelled `DEMO` in DB and UI |
| Human study | Usability test with classmates uses **no medical claims and no Hb collection**; images deleted after the test |

---

## 12. Testing Strategy

### 12.1 Test pyramid

| Level | Tooling | What | Target |
|---|---|---|---|
| Unit (Python core) | pytest | quality functions (known blurry/dark images), colour normalisation (deterministic output), feature extraction (shape, no NaN), **severity thresholds (table-driven, every WHO group & boundary value)**, JWT utils, conformal wrapper | ≥ 80% on `hemolens_core` |
| ML tests | pytest | model loads; output shape/range (Hb in 3–20); **ONNX–PyTorch parity**; **golden-image regression test** (5 fixed images → fixed predictions ± 0.05, catches accidental pipeline changes); latency budget test | All pass in CI |
| API integration | pytest + httpx TestClient + test DB (SQLite / Postgres service in CI) | auth flows, RBAC denial (ASHA accessing another facility → 403), upload validation (413/415), screening end-to-end with fixture images, pagination, analytics | Key endpoints covered |
| Frontend unit | Vitest + React Testing Library | SeverityChip, HbGauge, form validation, API error mapping | Critical components |
| E2E (should) | Playwright | Login → create patient → upload fixture image → see result → download PDF; supervisor reviews a case | 2–3 flows |
| Performance | Locust | 10–20 concurrent users on `/screenings`; record p50/p95 latency & error rate | p95 < 3 s locally |
| Security | Manual checklist + `pip-audit`, `npm audit`, OWASP ZAP baseline scan (optional) | – | No high-severity issues |
| Usability | 5–8 participants, task-based (complete a screening), **SUS questionnaire** + observations | – | SUS ≥ 70 |
| Acceptance | Test cases mapped to SRS requirements (traceability matrix) | – | All MUST requirements pass |

### 12.2 Test-case documentation

Maintain `docs/test_cases.xlsx` (or markdown) with: ID, requirement ID, description, steps, expected result, actual result, status, tester. This goes into the report appendix.

---

## 13. DevOps: Repo, CI/CD, Docker, Deployment

### 13.1 Monorepo layout

```
hemolens/
├── README.md                 # setup, run, architecture image, screenshots
├── docker-compose.yml        # postgres, backend, frontend (+ adminer)
├── .env.example
├── .pre-commit-config.yaml
├── .github/
│   ├── workflows/ci.yml      # lint + test (backend, core, frontend) + docker build
│   ├── ISSUE_TEMPLATE/
│   └── pull_request_template.md
├── docs/                     # srs.md, design.md, api.md, dataset_audit.md, experiments.md,
│                             # model_card.md, test_cases, ai_usage_log.md, meeting_notes/, diagrams/
├── ml/
│   ├── configs/
│   ├── notebooks/            # 01_eda, 02_classical_roi, 03_segmentation, 04_features_baselines,
│   │                         # 05_cnn, 06_hybrid_uncertainty, 07_final_evaluation
│   ├── src/
│   │   ├── hemolens_core/    # SHARED with backend: quality, color, features, severity, cam
│   │   └── hemolens_ml/      # training-only: data, segmentation, models, evaluation, export
│   ├── tests/
│   └── data/ (gitignored), artifacts/ (gitignored)
├── backend/                  # see §8.1  (installs ../ml/src/hemolens_core as a package)
└── frontend/                 # see §9.1
```

### 13.2 Git workflow

- Branches: `main` (always demo-able, protected), `dev` (integration), `feature/<area>-<short-desc>`, `fix/...`.
- **Pull requests mandatory** for `dev`/`main`, with at least 1 reviewer from the team. The PR template has a checklist (tests, docs, screenshots, "AI-assisted? which parts?").
- Conventional commits: `feat(api): add screening upload endpoint`, `fix(ml): mask threshold`, `docs: ...`.
- Weekly tag on `main`: `v0.1-week3`, etc. This shows progress to the guide.
- GitHub Projects Kanban: *Backlog → This Week → In Progress → Review → Done*. One issue per task, labelled by area (`ml`, `backend`, `frontend`, `docs`).
- **Never commit:** datasets, model binaries > 50 MB (use GitHub Releases / Drive / HF Hub), `.env`, notebook outputs with large images (use `nbstripout`).

### 13.3 CI (GitHub Actions)

On every PR and push to `dev`/`main`:
1. **core + backend job:** set up Python 3.11 → install → `ruff` + `black --check` → `pytest --cov` (Postgres service container) → upload coverage.
2. **frontend job:** Node 20 → `npm ci` → `eslint` → `vitest run` → `vite build`.
3. **docker job** (on `main`): build backend & frontend images (verifies the Dockerfiles).
4. *Should:* `pip-audit`, `npm audit --audit-level=high`.

CD: Vercel auto-deploys the frontend from `main`. The backend redeploys on push (HF Space git push / Render auto-deploy).

### 13.4 Docker

- **Backend image:** `python:3.11-slim`, install `opencv-python-headless`, `onnxruntime`, `lightgbm`, app code, model store. Run as non-root user, with `HEALTHCHECK` on `/health`. Target image < 1 GB (no PyTorch!).
- **Frontend image (local only):** multi-stage Node build → `nginx:alpine` serving `dist/`.
- **docker-compose:** `postgres:16` with a volume, `backend` (depends_on postgres healthy, runs `alembic upgrade head` on start), `frontend`, `adminer` (dev).

### 13.5 Environment variables (`.env.example`)

```
APP_ENV=dev
DATABASE_URL=postgresql+psycopg://hemolens:hemolens@postgres:5432/hemolens
JWT_SECRET=change-me-32-bytes-min
ACCESS_TOKEN_MINUTES=15
REFRESH_TOKEN_DAYS=7
CORS_ORIGINS=http://localhost:5173
STORAGE_BACKEND=local            # local | supabase
STORAGE_LOCAL_DIR=/data/storage
SUPABASE_URL=
SUPABASE_SERVICE_KEY=
SUPABASE_BUCKET=hemolens-private
MODEL_DIR=/app/model_store
MODEL_VERSION=hemolens-v1.0.0
MAX_UPLOAD_MB=10
CONFORMAL_ALPHA=0.10
ABSTAIN_MAX_INTERVAL=4.0
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

### 13.6 Cloud deployment steps (Week 10)

1. Supabase project → copy the Postgres connection string → run Alembic migrations → create a private bucket.
2. Backend → Hugging Face Space (Docker SDK) or Render web service → set env vars/secrets → verify `/ready`.
3. Frontend → Vercel → set `VITE_API_BASE_URL` → add the Vercel domain to `CORS_ORIGINS`.
4. Run `seed_demo_data.py` against the cloud DB (labelled DEMO). Create admin/supervisor/ASHA demo accounts.
5. Smoke test the full flow on a real Android phone (install the PWA).
6. Write `docs/deployment.md` with screenshots.

---

## 14. Team Structure & Responsibilities

### 14.1 Roles (4 members)

| Member | Primary role | Owns | Secondary |
|---|---|---|---|
| **M1: ML Lead** | Deep learning & segmentation | U-Net, CNN regressors, hybrid model, CAM, ONNX export, model packaging, model card | Helps M2 with evaluation |
| **M2: Data & CV Engineer** | Data, quality, features, evaluation | Dataset audit, manifest & splits, EDA, quality gate, colour normalisation, features, classical ML, conformal, severity module, evaluation report & figures | `hemolens_core` package maintainer |
| **M3: Backend & DevOps Lead** | API, DB, security, deployment | FastAPI, DB schema/migrations, auth/RBAC, ML-engine integration, storage, PDF, analytics endpoints, Docker, CI/CD, cloud deployment | API docs |
| **M4: Frontend & UX Lead + Documentation Coordinator** | PWA, dashboard, UX | Figma, React app, camera capture, result UI, dashboard, GIS map, PWA, usability test | Owns report compilation, PPT, UML diagrams |

**Everyone:** writes tests for their own code, reviews at least 2 PRs per week, contributes to the report chapters for their module, and **must be able to explain the whole system in the viva** (not just their part).

**3-member variant:** merge M1 + M2 into a single "ML & CV Lead". Drop the COULD items and ResNet-50 benchmarking. Annotation of extra masks becomes optional. M4 also takes PDF generation.

### 14.2 RACI for key deliverables (R = Responsible, A = Accountable, C = Consulted)

| Deliverable | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| Dataset manifest & splits | C | **R/A** | – | – |
| Segmentation model | **R/A** | C | – | – |
| Hb models & evaluation | R | **R/A** | – | – |
| `hemolens_core` package | C | **R/A** | C | – |
| API & DB | – | – | **R/A** | C |
| ML integration in backend | C | C | **R/A** | – |
| Frontend & dashboard | – | – | C | **R/A** |
| Deployment & CI | – | – | **R/A** | C |
| SRS & design docs | C | C | R | **R/A** |
| Final report | R | R | R | **A** |
| PPT & demo video | C | C | C | **R/A** |

### 14.3 Team rituals

- **Monday (30 min):** sprint planning, i.e. pick issues for the week.
- **Daily (10 min, WhatsApp/Meet async):** yesterday / today / blockers.
- **Friday (45 min):** demo of the week's work + update `docs/progress_log.md` + guide update email/meeting.
- **Guide meeting:** weekly or fortnightly. Keep minutes in `docs/meeting_notes/YYYY-MM-DD.md` (decisions, action items). These are very useful for the report and the viva.

---

## 15. Week-by-Week Roadmap (13 Weeks)

> Dates assume a start on **Mon 23 Nov 2026**. Shift them if the start date differs. Each week ends with a **Definition of Done (DoD)**.

### Phase overview

| Phase | Weeks | Goal | Milestone |
|---|---|---|---|
| P0: Foundation | 1 | Scope, research, setup, data | Synopsis + repo + datasets |
| P1: Data & Skeletons | 2–3 | EDA, splits, quality gate, backend/frontend skeletons | **Review 1** (SRS + design) |
| P2: Core ML | 3–6 | Segmentation, features, baselines, CNN, hybrid, uncertainty | First real model |
| P3: Integration | 6–8 | ML in backend, full UI, PDF, dashboard, GIS | **Review 2**: end-to-end demo |
| P4: Hardening | 9–10 | Testing, security, usability, deployment | Deployed v1.0 |
| P5: Documentation | 11–12 | Report, paper, PPT, video | Draft report |
| P6: Buffer & Viva | 13 | Fixes, rehearsals, submission | **Final submission** |

```mermaid
flowchart LR
    W1["W1<br/>Foundation"] --> W2["W2-3<br/>Data + Skeletons"]
    W2 --> R1(["Review 1"])
    W2 --> W4["W3-6<br/>Core ML"]
    W4 --> W6["W6-8<br/>Integration"]
    W6 --> R2(["Review 2<br/>E2E Demo"])
    W6 --> W9["W9-10<br/>Testing + Deploy"]
    W9 --> W11["W11-12<br/>Report + PPT"]
    W11 --> W13["W13<br/>Buffer + Viva"]
    W13 --> F(["Final Submission"])
```

---

### Week 1 (23–29 Nov): Foundation & Research

| Member | Tasks |
|---|---|
| All | Read **8–10 key papers** (see §22) and write a 1-paragraph summary each into `docs/literature_review.md` (problem, data, method, result, limitation). Finalise scope (this doc) with the guide. Agree on team rules. |
| M1 | Download Eyes-defy-anemia. Inspect masks. Set up a Kaggle/Colab notebook template with seeds + Drive mount. |
| M2 | Download CP-AnemiC (+ check ImageHB). **Dataset audit** (§6.1 checklist). Licence notes. |
| M3 | Create GitHub org/repo, monorepo skeleton, pre-commit, `.gitignore`, branch protection, Kanban board. FastAPI "hello" + Postgres in docker-compose. |
| M4 | Figma wireframes: ASHA flow (6–8 screens) + dashboard (3 screens). Colour palette & logo. Start SRS (IEEE 830 template). |

**Deliverables:** synopsis (revised for Major), literature review v1, dataset audit, repo live, wireframes v1.
**DoD:** every member can clone and run `docker compose up` (hello world). Datasets are on the shared Drive.

---

### Week 2 (30 Nov–6 Dec): Data Engineering & Skeletons

| Member | Tasks |
|---|---|
| M1 | Classical OpenCV ROI baseline + Dice evaluation. PyTorch `SegDataset` + albumentations pipeline. |
| M2 | `build_manifest.py` (unified schema). **Lock test split** + 5 folds. EDA notebook with all §6.3 figures. WHO severity module + unit tests. |
| M3 | SQLAlchemy models + first Alembic migration. Auth (register-by-admin, login, refresh, me). RBAC deps. Users/patients CRUD + tests. |
| M4 | React + Vite + TS + MUI setup, theme, routing, AppShell, Login page, Axios + JWT interceptor, ProtectedRoute/RoleGate. Finalise SRS v1 with use-case diagram. |

**Deliverables:** `manifest.csv` (committed), EDA figures, auth API working in Swagger, login UI working against the API.
**DoD:** CI pipeline green (lint + tests) on `dev`.

---

### Week 3 (7–13 Dec): Segmentation v1, Quality Gate, Upload Flow (mock ML)

| Member | Tasks |
|---|---|
| M1 | Train U-Net (ResNet-34 and MobileNetV2 encoders) on Eyes-defy-anemia under the fixed split. Log to MLflow. Visual results grid. |
| M2 | `hemolens_core/quality.py` + synthetic degradation generator + threshold calibration experiment. Colour normalisation functions (gray-world, shades-of-gray, CLAHE-L). |
| M3 | Storage service (local) + `POST /screenings` with a **MockPredictor** (returns fake but schema-correct results). Image validation + EXIF strip. `POST /quality/check` wired to the real quality module. |
| M4 | Patients list/form/detail pages. New Screening Wizard: consent, capture guide, camera with oval overlay, preview, upload. Result screen against the mock API. |

**Deliverables:** U-Net v1 with Dice reported. Quality gate integrated. Full UI flow working with the mock.
**Milestone, Review 1 (end of Week 3):** present SRS, architecture, DB design, UML (use case, DFD L0/L1, ER, class, sequence), EDA findings, wireframes and the live skeleton demo.
**DoD:** an ASHA user can log in, add a patient, capture/upload a photo, get a quality verdict and see a (mock) result.

---

### Week 4 (14–20 Dec): Segmentation Finalised, Features & Baselines

| Member | Tasks |
|---|---|
| M1 | Run the U-Net on CP-AnemiC. Team annotates 50–100 masks in CVAT (all members ~1 h). Fine-tune. Compare Dice before/after. Choose the final segmenter. ONNX export + parity test. |
| M2 | Feature extraction (§7.4) for all samples (cached parquet). Correlation/MI analysis. Baselines: Dummy, single-feature linear, Ridge, SVR, RF, LightGBM, XGBoost under grouped 5-fold CV. Model comparison table v1. |
| M3 | `ml_engine/registry.py` + `pipeline.py` orchestrator using the real segmenter ONNX + quality + normalisation. Save ROI/mask images. Model-version table + seed. |
| M4 | Result screen polish (Hb gauge, severity chip, image tabs). Patient history trend chart (Recharts). Manual ROI editor (canvas rectangle). |

**Deliverables:** final segmentation model + table. Baseline Hb results (first real MAE!).
**DoD:** backend returns a real ROI mask overlay for an uploaded image.

---

### Week 5 (21–27 Dec): Deep Learning Regression & Severity/Screening Metrics

| Member | Tasks |
|---|---|
| M1 | CNN regression: MobileNetV3-L, EfficientNet-B0, ResNet-50 on masked ROI crops (two-stage fine-tuning, Huber loss, geometric aug, TTA). CV MAE table + CPU latency + params. |
| M2 | Colour-normalisation ablation on the best baseline. Feature selection inside CV. SHAP analysis. Classification metrics at WHO thresholds (sens/spec/AUC) for the baselines. |
| M3 | Report service (ReportLab PDF) + `diet_advice.yaml`. Analytics endpoints (summary, trends, geo with min-group rule). Seed script for synthetic demo data. |
| M4 | Dashboard: KPI cards, severity donut, weekly trend, facility bar, screenings DataGrid with server-side pagination/filters. |

**Deliverables:** CNN results table. PDF download working. Dashboard v1 with demo data.
**DoD:** a supervisor can log in and see a populated dashboard. An ASHA user can download a PDF.

> Holiday note: the last week of December may have breaks. Weeks 5–6 deliberately contain parallelisable work and Week 13 is buffer.

---

### Week 6 (28 Dec–3 Jan): Hybrid Model, Uncertainty, Explainability → First Real E2E

| Member | Tasks |
|---|---|
| M1 | Hybrid model (CNN embedding → PCA → + features + metadata → LightGBM) and weighted ensemble. CAM implementation (NumPy) + Grad-CAM analysis figures. Export the CNN with a feature-map output. |
| M2 | Conformal intervals (MAPIE CV+ / CQR) + coverage check. Abstention policy + selective-prediction curve. Cross-population experiments (IT→IN, adults→children). |
| M3 | **Integrate the real predictor** (CNN ONNX + GBM + conformal + severity + CAM) into the pipeline, replacing the mock. Latency profiling. Golden-image tests. |
| M4 | GIS heatmap page (Leaflet + heat layer + filters). Heatmap overlay slider on the result screen. "Why this result" section. |

**Deliverables:** **first true end-to-end prediction** with interval, severity and heatmap.
**DoD:** the full pipeline runs locally in < 3 s per image. All tests are green.

---

### Week 7 (4–10 Jan): Model Freeze & Final Evaluation · Security Hardening

| Member | Tasks |
|---|---|
| M1 + M2 | **Choose the final model on CV results → evaluate ONCE on the locked test set.** Produce the final metrics, Bland–Altman, ROC, calibration/coverage, severity confusion, subgroup tables and ablation table. Package `hemolens-v1.0.0` + model card. |
| M3 | Reviews endpoint + lab-Hb feedback + `/analytics/model-agreement`. Audit logs. Rate limiting. CORS. Refresh-token revocation. Security checklist pass. |
| M4 | Review queue UI. Admin pages (users, facilities, model info page showing metrics from `metadata.json`). PWA manifest + service worker + install test on Android. |

**Milestone, Review 2 (end of Week 7):** live end-to-end demo + model results + architecture walkthrough.
**DoD:** model frozen (no more architecture changes after this, only bug fixes). Results documented in `docs/results.md`.

---

### Week 8 (11–17 Jan): Integration Polish & UX

| Member | Tasks |
|---|---|
| M1 | Failure-case analysis (worst 20 predictions: why?). Streamlit ML Lab (*could*). Help M3 optimise inference (ONNX graph optimisation, threads). |
| M2 | All evaluation figures in report quality (consistent style, 300 dpi). Write the methodology + results draft sections. |
| M3 | Error handling and consistent error codes. Retake loop UX support (`/quality/check` tips). Background PDF generation. API docs examples. |
| M4 | End-to-end UX polish: loading/empty/error states, responsive layouts, accessibility pass. *Could:* Hindi i18n, offline queue. |

**DoD:** a non-team classmate can complete a screening without help.

---

### Week 9 (18–24 Jan): Testing Sprint

| Member | Tasks |
|---|---|
| All | **Bug bash** (each member tests another member's module). Fill the test-case document. |
| M1/M2 | ML test suite (parity, golden images, range checks). Coverage of `hemolens_core` ≥ 80%. |
| M3 | API integration tests, RBAC negative tests, Locust load test + results table. |
| M4 | Vitest component tests. Playwright E2E for 2 flows. **Usability study** (5–8 users, SUS form, observation notes). |

**Deliverables:** test report (unit/integration/E2E/performance/usability), bug list closed.
**DoD:** zero open *critical/high* bugs.

---

### Week 10 (25–31 Jan): Deployment & Ops

| Member | Tasks |
|---|---|
| M3 | Production Dockerfile, Supabase DB + storage, HF Space/Render deploy, Vercel deploy, env secrets, CI → CD. `docs/deployment.md`. |
| M4 | Production build config, PWA install test on 2–3 Android phones, README with screenshots/GIFs, user manual (ASHA + supervisor). |
| M1/M2 | Verify cloud predictions = local predictions (parity on 20 images). Write the model card + limitations section. |
| All | Record the **backup demo video** (5–7 min, with voice-over). |

**Deliverables:** public URLs live, demo accounts, user manual, demo video v1.
**DoD:** the full flow works on a phone over mobile data, using the cloud deployment.

---

### Week 11 (1–7 Feb): Feature Freeze · Stretch Goals · Report Writing

| Member | Tasks |
|---|---|
| All | **Feature freeze** (only bug fixes after this). If ahead: offline sync, Hindi, Capacitor APK, QR verification. |
| M4 (A) + all (R) | Final report chapters 1–5 drafted (see §18.3). UML diagrams finalised. |
| M1 + M2 | Research paper draft (IEEE conference format, 6 pages), suitable for a national conference or a UGC-CARE journal. |

**DoD:** complete first draft of the report reviewed by the guide.

---

### Week 12 (8–14 Feb): Report, PPT, Poster

| Member | Tasks |
|---|---|
| All | Incorporate guide feedback. Plagiarism check (keep similarity within the college limit, typically < 10–15%). References in IEEE style. |
| M4 | Final PPT (~18–22 slides, §18.4). Poster (if required). Final demo video. |
| M3 | Final deployment check, tag `v1.0.0` release on GitHub with release notes. |
| All | **Two full dry runs** of presentation + demo + viva Q&A (§20). |

**DoD:** report PDF, PPT, video and code release all ready.

---

### Week 13 (15–21 Feb): Buffer, Viva Preparation & Submission

- Fix any last issues (no new features).
- Rehearse the demo on **both** local and cloud setups. Keep the video ready as a fallback.
- Every member rehearses explaining **every** module (cross-training).
- Submit the report, code (GitHub link + zip), video and paper (if applicable).

---

### 15.1 Consolidated milestone table

| Milestone | Week | Evidence |
|---|---|---|
| M0: Scope approved | 1 | Signed synopsis, this roadmap |
| M1: Data ready | 2 | `manifest.csv`, EDA notebook |
| M2: Review 1 | 3 | SRS, design docs, skeleton demo |
| M3: Segmentation final | 4 | Dice table, ONNX model |
| M4: First real Hb model | 4–5 | Baseline table |
| M5: End-to-end prediction | 6 | Live demo |
| M6: Model freeze + Review 2 | 7 | Final metrics, model card |
| M7: Tested system | 9 | Test report, SUS score |
| M8: Deployed v1.0 | 10 | Public URLs, demo video |
| M9: Report draft | 11 | Draft PDF |
| M10: Final submission | 13 | Report, PPT, code, video |

---

## 16. Risk Register

| # | Risk | Probability | Impact | Mitigation | Contingency |
|---|---|---|---|---|---|
| R1 | Dataset download/licence issue | Low | High | Audit in Week 1; two datasets identified | Use whichever is available; Eyes-defy-anemia alone is enough for the MVP |
| R2 | Small dataset → weak DL performance | **High** | Medium | Strong hand-crafted baseline; pretrained backbones; hybrid model; honest reporting | Present the classical/hybrid model as final; frame DL as a comparative study |
| R3 | Domain shift (dataset photos vs normal phone photos) | **High** | High | Colour normalisation; quality gate; capture guide; cross-population analysis; abstention | Clearly state the limitation; accuracy claims are made only on dataset test images; live demo shows the pipeline |
| R4 | Segmentation fails on new images | Medium | High | Fine-tune with extra annotations; ROI checks | Manual ROI fallback in UI |
| R5 | Data leakage → inflated results | Medium | **Very high** (viva credibility) | §6.5 rules; grouped CV; locked test set; code review of the splitting code | Re-run the evaluation if leakage is found, and document it |
| R6 | Free-tier hosting limits / cold starts | High | Medium | ONNX (small image); HF Spaces; local Docker demo | Demo locally + video |
| R7 | Team member unavailable (exams, illness) | Medium | Medium | Cross-training; documented code; PR reviews | 3-member scope variant (§14.1) |
| R8 | Scope creep (too many features) | **High** | High | MoSCoW; feature freeze in Week 11; guide approval for additions | Drop COULD items first |
| R9 | Holiday/exam weeks reduce velocity | Medium | Medium | Buffer week 13; front-load ML work | Move COULD items to future scope |
| R10 | Over-claiming medical accuracy in viva | Medium | High | Disclaimers; intervals; model card; rehearsed answers | – |
| R11 | Integration bugs between ML and backend (train–serve skew) | Medium | High | Shared `hemolens_core`; golden-image tests; parity tests | – |
| R12 | Loss of work | Low | High | GitHub + Drive; weekly tags; model artefacts backed up | – |

---

## 17. AI Usage Policy (Moderate Use)

The project explicitly uses AI **moderately**. AI is a helper; the team owns the thinking, the decisions and the understanding.

### 17.1 Allowed uses (✅)

- Understanding concepts (e.g. "explain conformal prediction"), then verifying them against official docs or papers.
- Generating **boilerplate**: config files, CRUD endpoints, Pydantic schemas, MUI layout scaffolding, Dockerfiles, CI YAML.
- Debugging help (explaining error messages, suggesting fixes).
- Writing **test-case skeletons** that the team then completes and verifies.
- Code review suggestions and refactoring ideas.
- Grammar and clarity polishing of report text **written by the team**.
- Generating diagram code (Mermaid/PlantUML) from the team's own design.

### 17.2 Not allowed (❌)

- Generating core ML logic (feature engineering design, splitting/evaluation protocol, model selection decisions) without understanding it line by line.
- **Fabricating** results, metrics, plots, references or dataset descriptions. Every number in the report must come from our own logged experiments.
- Writing report chapters wholesale.
- Presenting AI-generated synthetic medical data as real.

### 17.3 Rules

1. **Explain-back rule:** whoever commits AI-assisted code must be able to explain every line to a teammate during PR review. If they cannot, the code is not merged.
2. **AI usage log** (`docs/ai_usage_log.md`): date · member · tool · purpose · what was accepted/modified. A few lines per week is enough.
3. **Target split:** roughly ≤ 25–30% AI-assisted code, concentrated in boilerplate/UI scaffolding. Core ML pipeline, evaluation, architecture and the report are **team-authored**.
4. Mention AI-tool usage transparently in the report's methodology/acknowledgement section.
5. Verify every AI-suggested reference actually exists (AI tools invent citations).

---

## 18. Documentation & Academic Deliverables

### 18.1 Documents list

| Document | Week | Owner |
|---|---|---|
| Synopsis (revised for Major) | 1 | M4 + all |
| Literature review | 1–2 | All |
| SRS (IEEE 830 style: functional, non-functional, use cases, constraints) | 2–3 | M4 |
| System design document (architecture, DB, API, UML) | 3 | M3 + M4 |
| Dataset audit & data card | 1–2 | M2 |
| Experiment log | 3–7 | M1 + M2 |
| Model card | 7 | M1 |
| Test plan & test report | 9 | All |
| Deployment guide + README | 10 | M3 |
| User manual | 10 | M4 |
| Final project report | 11–12 | All (M4 accountable) |
| Research paper (optional, recommended) | 11–12 | M1 + M2 |
| PPT + demo video + poster | 12 | M4 |

### 18.2 UML / diagram list for the report

1. Use-case diagram (actors: ASHA, Supervisor, Admin, ML Engine)
2. DFD Level 0 (context), Level 1, Level 2 (screening process)
3. ER diagram (§8.2)
4. Class diagram (backend services + ML engine classes)
5. Sequence diagrams: login, screening (§5.3), review
6. Activity diagram: screening wizard with quality/abstain branches
7. State diagram: screening status lifecycle
8. Component diagram + deployment diagram (§5.2)
9. ML pipeline diagram (§7.0) + U-Net architecture figure
10. Gantt chart (draw in Excel/ProjectLibre from §15)

### 18.3 Final report outline (~70–90 pages)

1. **Introduction:** background (anaemia, India, NFHS-5, Anaemia Mukt Bharat), motivation, problem statement, objectives, scope, SDG 3, report organisation
2. **Literature Review:** conjunctival pallor studies, smartphone Hb estimation, segmentation methods, CNN approaches, uncertainty/XAI in medical AI, comparison table of 10–15 papers, research gap
3. **Requirement Analysis:** SRS summary, feasibility (technical, economic, operational), hardware/software requirements
4. **System Design:** architecture, modules, DB design, API design, UML diagrams, UI design
5. **Dataset & Methodology:** datasets, preprocessing, quality gate, segmentation, colour normalisation, features, models, training protocol, uncertainty, explainability, severity logic
6. **Implementation:** tech stack, key algorithms with pseudo-code, code-structure highlights, screenshots
7. **Testing:** strategy, test cases, performance, security, usability (SUS)
8. **Results & Discussion:** segmentation results, model comparison, ablations, final test metrics, Bland–Altman, cross-population, uncertainty, XAI examples, failure analysis, comparison with literature
9. **Limitations, Ethics & Future Scope**
10. **Conclusion**
- References (IEEE style) · Appendices (API spec, test cases, user manual, AI usage statement, plagiarism report)

### 18.4 Final PPT structure (~20 slides)

1. Title (update **"Minor" → "Major Project"**, new title + team + guide)
2. Problem & motivation (NFHS-5 statistics, invasive testing gap)
3. Objectives (O1–O5)
4. Literature survey & research gap (table)
5. Proposed solution overview (Overview.png, redesigned)
6. System architecture (§5.1)
7. Datasets & EDA
8. Quality gate
9. Segmentation (classical vs U-Net, visuals)
10. Features & colour normalisation
11. Models & training protocol
12. Results: model comparison table
13. Results: Bland–Altman, ROC, coverage
14. Explainability (CAM + SHAP)
15. Application walkthrough (screenshots: PWA)
16. Dashboard & GIS heatmap
17. Testing & performance (latency, SUS)
18. Limitations & ethics
19. Future scope
20. Conclusion + references + thank you

### 18.5 Research paper plan (bonus marks + CV value)

- **Working title:** *"HemoLens: An Uncertainty-Aware, Explainable Pipeline for Smartphone-Based Haemoglobin Estimation from Palpebral Conjunctiva Images"*
- **Contributions to claim:** (1) end-to-end pipeline with quality gating & learned segmentation; (2) systematic comparison of hand-crafted, CNN and hybrid regressors under patient-grouped CV; (3) conformal intervals with abstention for safer screening; (4) cross-population evaluation (Italy / India / Ghana).
- **Target venues:** IEEE-sponsored national/international student conferences, or Springer conference proceedings. Check the venue's legitimacy (avoid predatory journals).

---

## 19. Final Demo Script (≈ 8 minutes)

1. **(30 s) Hook:** "57% of Indian women are anaemic; testing needs blood. Can a photo help screen?"
2. **(60 s) Architecture slide:** a 3-layer story (capture → AI pipeline → dashboard).
3. **(2.5 min) Live ASHA flow on a phone:** log in → create patient (age, sex, pregnancy) → consent → capture guide → **upload a deliberately blurry photo → rejected with a tip** → upload a good test image (from the held-out dataset) → result: Hb + range + severity + heatmap → open the PDF.
4. **(1.5 min) Supervisor dashboard:** KPIs → trend → **GIS heatmap** → review queue → enter lab Hb → model-agreement card updates.
5. **(1.5 min) ML results:** segmentation visuals, model comparison table, Bland–Altman, cross-population drop, and what we learned.
6. **(30 s) Ethics & limitations:** disclaimer, abstention, model card.
7. **(30 s) Future scope & close.**

**Demo safety checklist:** local Docker running · cloud URL warmed up 10 min before · test images on the phone · demo accounts written down · video on a USB drive · phone charged + hotspot ready.

---

## 20. Viva Preparation: Expected Questions

| Question | Key points for the answer |
|---|---|
| Why the conjunctiva, not the face/nail/palm? | Thin mucosa, no melanin interference, visible capillaries; clinically used for pallor; less affected by skin tone |
| Why regression and not only classification? | Hb is continuous; regression gives severity for any WHO group (age/sex/pregnancy); classification metrics are derived from it |
| How do you handle lighting differences? | Colour normalisation (shades-of-gray, gray-world), quality gate (exposure/glare/colour cast), capture guide; reference card as future work |
| What is a U-Net? Why Dice loss? | Encoder–decoder with skip connections; Dice handles class imbalance (small ROI vs large background) |
| Why transfer learning on a small dataset? | Pretrained low-level features; fewer parameters to learn; two-stage fine-tuning |
| How did you prevent data leakage? | Patient-grouped stratified split, locked test set, fitting pipelines inside folds, no colour augmentation for regression |
| What is conformal prediction? | Distribution-free method; uses calibration residuals to create intervals with guaranteed coverage (e.g. 90%) under exchangeability |
| What do Grad-CAM/CAM show? Is it proof? | Spatial regions influencing the output; a sanity check, **not** a causal proof |
| What is a Bland–Altman plot and why use it? | Agreement between two measurement methods: bias and limits of agreement; standard in clinical method comparison (correlation alone is misleading) |
| Your MAE is X. Is that clinically useful? | Compare it with the WHO category width (~1–3 g/dL) and with literature; useful for **screening/triage**, not diagnosis; intervals + referral |
| What happens with a bad photo? | Quality gate rejects it with specific tips; ROI checks; manual ROI fallback; abstention |
| Why FastAPI? Why PostgreSQL? Why ONNX? | Async + automatic validation + docs; relational analytics + integrity; lightweight runtime without PyTorch |
| How is patient data secured? | JWT + RBAC + facility scoping, bcrypt, HTTPS, private bucket + signed URLs, EXIF strip, audit logs, data minimisation |
| How would you scale it to 1 lakh users? | Stateless API behind a load balancer, task queue (Celery/Redis) for inference, model server (Triton/TorchServe), read replicas, CDN, object storage |
| Bias concerns? | Datasets from 3 countries; subgroup metrics; children vs adults shift; need for larger Indian multi-site data |
| What was the hardest problem? | (Prepare a genuine story, e.g. domain shift on CP-AnemiC → annotation + fine-tuning) |
| How did you use AI tools? | Moderate, logged, boilerplate-focused; explain-back rule (§17) |
| What is train–serve skew and how did you avoid it? | Different preprocessing in training vs production; avoided with the shared `hemolens_core` package + golden tests |

---

## 21. Future Scope

1. **Clinical validation study** with IEC approval at a partner hospital/PHC: paired photos + CBC, multi-device, Indian multi-state data.
2. **Colour reference card** in the frame for true colour calibration.
3. **On-device inference** (TFLite / ONNX Runtime Mobile) for fully offline rural use.
4. **Native Android app** (Capacitor/Flutter) with guided auto-capture (eyelid detection on live video).
5. **Multi-modal fusion:** conjunctiva + fingernail bed + palm images.
6. **Active learning / MLOps:** use supervisor-entered lab Hb to retrain periodically; drift monitoring.
7. **Integration** with government health systems (ABDM / ABHA ID, FHIR) and SMS alerts for severe cases.
8. Vision Transformers / foundation models (DINOv2 embeddings) once larger datasets are available.
9. Federated learning across hospitals for privacy-preserving training.

---

## 22. References

> Verify every reference (title, authors, year, DOI) before putting it in the report. Use IEEE style.

1. "Eyes Defy Anemia", *Scientific Reports* (2025). https://www.nature.com/articles/s41598-025-32343-w (from the existing PPT)
2. G. Dimauro et al., *Eyes-defy-anemia* dataset (palpebral conjunctiva images with Hb, Italy & India). Kaggle / IEEE DataPort. Also the associated papers by Dimauro et al. on anaemia detection from conjunctiva images.
3. CP-AnemiC: A conjunctival pallor dataset of Ghanaian children (6–59 months) with Hb levels, Mendeley Data, plus the associated benchmark paper.
4. ImageHB dataset project: https://bdtd.github.io/ImageHB/ (from the PPT; verify availability)
5. Smartphone conjunctiva study (2021): https://pmc.ncbi.nlm.nih.gov/articles/PMC8279386/ (from the PPT)
6. S. Collings et al., "Non-invasive detection of anaemia using digital photographs of the conjunctiva," *PLoS ONE*, 2016 (erythema index, high hue ratio).
7. O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015.
8. A. Howard et al., "Searching for MobileNetV3," ICCV 2019. M. Tan, Q. Le, "EfficientNet," ICML 2019. K. He et al., "Deep Residual Learning," CVPR 2016.
9. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks," ICCV 2017. B. Zhou et al., "Learning Deep Features for Discriminative Localization (CAM)," CVPR 2016.
10. S. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions (SHAP)," NeurIPS 2017.
11. A. Angelopoulos, S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," 2021. Y. Romano et al., "Conformalized Quantile Regression," NeurIPS 2019.
12. J. M. Bland, D. G. Altman, "Statistical methods for assessing agreement between two methods of clinical measurement," *The Lancet*, 1986.
13. M. Mitchell et al., "Model Cards for Model Reporting," FAT\* 2019.
14. WHO, *Guideline on haemoglobin cutoffs to define anaemia in individuals and populations*, 2024 (and WHO 2011 VMNIS document).
15. Ministry of Health & Family Welfare, *National Family Health Survey (NFHS-5), 2019–21*; *Anaemia Mukt Bharat* programme guidelines.
16. Digital Personal Data Protection Act, 2023 (India); ICMR National Ethical Guidelines for Biomedical and Health Research, 2017.
17. Official docs: FastAPI, SQLAlchemy, PyTorch, segmentation_models_pytorch, scikit-learn, LightGBM, MAPIE, OpenCV, React, MUI, Leaflet.

---

## 23. Appendices

### Appendix A: Week-0 setup checklist (before Week 1 starts)

- [ ] Guide approves the project title + scope (show §1, §3, §15 of this doc)
- [ ] Team roles finalised (§14)
- [ ] GitHub organisation + repo + Projects board
- [ ] Shared Google Drive: `/datasets`, `/models`, `/docs`, `/media`
- [ ] Accounts: Kaggle (phone-verified for GPU), Google Colab, Figma, Supabase, Vercel, Hugging Face, (Render)
- [ ] Communication group + weekly meeting slot fixed
- [ ] Every laptop: Python 3.11, Node 20, Docker, Git, VS Code
- [ ] Read §6.5 (leakage rules) and §17 (AI policy) together as a team

### Appendix B: Definition of Done (global)

A task is **Done** only when: the code is merged via a reviewed PR · tests are added and CI is green · it is documented (docstring/README/API description) · it was demoed in the Friday meeting · the Kanban card has moved to Done.

### Appendix C: Experiment log template (`docs/experiments.md`)

| Exp ID | Date | Owner | Data/Split | Model & key params | Normalisation | CV MAE (mean ± std) | CV AUC | Notes / Decision |
|---|---|---|---|---|---|---|---|---|
| E001 | 2026-12-15 | M2 | v1, 5-fold grouped | Dummy mean | – | – | – | Reference |
| E002 | … | … | … | LightGBM, 300 trees, lr 0.05 | shades-of-gray | … | … | … |

### Appendix D: Weekly progress log template (`docs/progress_log.md`)

```
## Week N (dates)
Planned: ...
Done: ...
Not done (why): ...
Metrics/evidence: (links to PRs, MLflow runs, screenshots)
Blockers / help needed from guide: ...
Next week plan: ...
```

### Appendix E: Functional requirements summary (seed for SRS)

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | The system shall authenticate users with phone/email + password and issue JWTs | Must |
| FR-02 | The system shall enforce role-based access (ASHA, Supervisor, Admin) and facility scoping | Must |
| FR-03 | ASHA users shall create and search patients with age, sex, pregnancy status and consent | Must |
| FR-04 | The system shall accept JPEG/PNG images ≤ 10 MB via camera or file upload | Must |
| FR-05 | The system shall assess image quality and reject unusable images with reasons | Must |
| FR-06 | The system shall segment the palpebral conjunctiva automatically, with a manual fallback | Must / Should |
| FR-07 | The system shall estimate Hb (g/dL) and map it to WHO severity using patient group | Must |
| FR-08 | The system shall display a prediction interval and abstain when confidence is low | Should |
| FR-09 | The system shall display an explanation heatmap and top contributing features | Should |
| FR-10 | The system shall store screenings with GPS, timestamp, model version and quality data | Must |
| FR-11 | The system shall generate a downloadable PDF report | Should |
| FR-12 | Supervisors shall view analytics (KPIs, trends, distributions) | Must |
| FR-13 | Supervisors shall view a geographic heatmap of anaemia cases | Should |
| FR-14 | Supervisors shall review screenings and record lab Hb values | Should |
| FR-15 | Admins shall manage users, facilities and view model information & audit logs | Should |
| FR-16 | The app shall be installable as a PWA and queue captures offline | Should / Could |

**Non-functional:** NFR-01 latency p95 < 3 s · NFR-02 usability SUS ≥ 70 · NFR-03 security (OWASP top-10 mitigations) · NFR-04 availability (best effort on free tier, local fallback) · NFR-05 maintainability (≥ 70% test coverage of core, lint-clean) · NFR-06 portability (Docker) · NFR-07 privacy (data minimisation, EXIF strip, aggregation) · NFR-08 transparency (model card, version in every result).

### Appendix F: Glossary

| Term | Meaning |
|---|---|
| Palpebral conjunctiva | Inner surface of the eyelid (pulled-down lower lid), used for pallor assessment |
| Hb | Haemoglobin concentration in blood (g/dL) |
| ROI | Region of Interest (here, the conjunctiva pixels) |
| Dice / IoU | Overlap metrics for segmentation quality |
| MAE / RMSE / R² | Regression error metrics |
| Sensitivity / Specificity | True-positive rate / true-negative rate for anaemia detection |
| Bland–Altman | Agreement analysis between two measurement methods |
| Conformal prediction | Method for statistically valid prediction intervals |
| CAM / Grad-CAM | Heatmap explanation methods for CNNs |
| SHAP | Feature-attribution method for ML models |
| ONNX | Open format for portable, fast model inference |
| PWA | Progressive Web App: installable web app with offline support |
| RBAC | Role-Based Access Control |
| ASHA | Accredited Social Health Activist (community health worker in India) |
| Train–serve skew | Mismatch between training and production preprocessing |

---

### Final note

This roadmap aims for a **reasonable but impressive** depth: every MUST item can be achieved in 3 months by a 3–4 member team using free tools, and every SHOULD item adds clear academic value. The project's strength is not one fancy model. It comes from **doing the full lifecycle correctly**: clean data protocol → learned segmentation → honest evaluation → uncertainty & explainability → secure, deployed, usable software.

**Next step:** review this document, mark any changes (scope, team size, start date, tech choices), and then give the go-ahead to start **Week 1 / Phase 0**.
