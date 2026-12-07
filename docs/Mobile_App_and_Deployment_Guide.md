# OcuSense — Standalone Android Mobile App & Deployment Guide

## 1. 100% Standalone On-Device Android App (No Laptop Required!)
OcuSense's native Android app (`frontend/android/`, `appId: in.ocusense.screening`) bundles the real trained **`ocusense-v1.0.0`** model weights directly inside the APK:
- **`ocusense_mobile_bundle.json` (`97 KB`)**: All 180 exact trained `HistGradientBoostingRegressor` trees, WHO 2024 haemoglobin cutoffs, Anaemia Mukt Bharat nutrition/referral rules, and model card metrics.
- **`cnn_weights.bin` (`237 KB`)**: Exact BatchNorm-fused 4-layer `ConjunctivaCNNRegressor` Float32 weights (verified `< 1e-5` numerical equivalence with PyTorch) with on-device GAP-Linear CAM saliency visualization.
- **On-Device Clinical Workflow**: Native Android camera, quality gate, conjunctiva ROI segmentation + manual crop override, hybrid Hb prediction + 90% conformal intervals, local patient/screening storage, Leaflet GIS view, CSV export, and **on-device `jsPDF` A4 reports** — all running completely offline inside your Android phone with **zero laptop or server needed**.

*(Optional)*: Clinics can also switch the app to **Remote FastAPI Server** mode from the top-bar badge to sync across multiple devices via `http://<SERVER-IP>:8000`.

---

## 2. Building `OcuSense-debug.apk`

### Option A: One-Click Cloud Build via GitHub Actions (No Local Android Studio Required)
1. Push this project to a GitHub repository.
2. Open **Actions -> Build OcuSense Android APK -> Run workflow**.
3. Download **`OcuSense-debug-apk`** (`app-debug.apk`) and install it on your Android phone.
4. Open **OcuSense** — it boots straight into **On-Device AI (Standalone)** mode and works completely independently!

### Option B: Local Build with Android Studio / SDK
```bash
cd frontend
npm install
npm run build
npx cap sync android
cd android && ./gradlew assembleDebug
# APK output: frontend/android/app/build/outputs/apk/debug/app-debug.apk
```

---

## 3. Clinical Field Capture Protocol (Standardized Lighting)
1. Sign in with any demo role (`asha@hemolens.in / asha123`, `doctor@hemolens.in / doctor123`, `admin@hemolens.in / admin123`).
2. Seat the patient facing **indirect natural daylight** (shade or open window; avoid harsh flash glare).
3. Tap **Live Eyelid Camera**, gently pull down the lower eyelid, and align the inner **palpebral conjunctiva** inside the oval guide.
4. Optionally drag a custom box on the preview if you want to manually specify the exact conjunctiva crop.
5. Tap **Analyze Haemoglobin & Screen** -> view Hb (`g/dL`), 90% conformal interval, ROI + CNN CAM heatmap, WHO 2024 severity, dietary guidance, and tap **Download PDF Report**.
