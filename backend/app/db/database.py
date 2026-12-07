"""SQLite schema initialization and deterministic demo seeding for HemoLens prototype."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from app.core.security import hash_password


def resolve_db_path(db_path: str | None = None) -> Path:
    """Resolve database path from explicit argument, environment variable, or default."""
    raw = db_path or os.environ.get("HEMOLENS_DB_PATH") or "backend/data/hemolens.db"
    path = Path(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection configured with row dicts and foreign keys."""
    resolved = resolve_db_path(db_path)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | None = None) -> None:
    """Create HemoLens relational tables if they do not exist."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS facilities (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                block TEXT NOT NULL,
                district TEXT NOT NULL,
                state TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                phone TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('asha', 'supervisor', 'admin')),
                facility_id TEXT NOT NULL REFERENCES facilities(id),
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patients (
                id TEXT PRIMARY KEY,
                patient_code TEXT UNIQUE NOT NULL,
                display_name TEXT,
                age_years REAL NOT NULL,
                sex TEXT NOT NULL CHECK (sex IN ('F', 'M', 'O')),
                is_pregnant INTEGER NOT NULL DEFAULT 0,
                trimester INTEGER,
                village TEXT NOT NULL,
                facility_id TEXT NOT NULL REFERENCES facilities(id),
                created_by TEXT NOT NULL REFERENCES users(id),
                consent_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_versions (
                id TEXT PRIMARY KEY,
                version TEXT UNIQUE NOT NULL,
                metrics_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS screenings (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL REFERENCES patients(id),
                performed_by TEXT NOT NULL REFERENCES users(id),
                model_version_id TEXT NOT NULL REFERENCES model_versions(id),
                status TEXT NOT NULL CHECK (status IN ('completed', 'rejected_quality', 'low_confidence', 'failed')),
                hb_pred REAL,
                hb_low REAL,
                hb_high REAL,
                anemia_prob REAL,
                severity TEXT NOT NULL CHECK (severity IN ('normal', 'mild', 'moderate', 'severe', 'unknown')),
                threshold_used REAL,
                borderline INTEGER NOT NULL DEFAULT 0,
                roi_source TEXT NOT NULL,
                quality_json TEXT NOT NULL,
                top_features_json TEXT NOT NULL,
                lat REAL,
                lon REAL,
                original_key TEXT,
                roi_key TEXT,
                heatmap_key TEXT,
                report_key TEXT,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                captured_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reviews (
                id TEXT PRIMARY KEY,
                screening_id TEXT NOT NULL REFERENCES screenings(id),
                reviewer_id TEXT NOT NULL REFERENCES users(id),
                lab_hb REAL,
                decision TEXT NOT NULL CHECK (decision IN ('agree', 'disagree', 'refer')),
                remark TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT REFERENCES users(id),
                action TEXT NOT NULL,
                entity TEXT NOT NULL,
                entity_id TEXT,
                ip TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_screenings_patient_time ON screenings(patient_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_screenings_severity ON screenings(severity);
            CREATE INDEX IF NOT EXISTS idx_patients_facility ON patients(facility_id);
            """
        )
        conn.commit()
    finally:
        conn.close()


def seed_demo_data(db_path: str | None = None) -> None:
    """Populate idempotent Indore-district synthetic demo records for immediate testing."""
    conn = get_connection(db_path)
    try:
        existing_fac = conn.execute("SELECT COUNT(*) FROM facilities").fetchone()[0]
        if existing_fac > 0:
            return

        facilities = [
            ("fac-sanwer", "PHC Sanwer", "Sanwer", "Indore", "Madhya Pradesh", 22.975, 75.828),
            ("fac-mhow", "CHC Mhow", "Mhow", "Indore", "Madhya Pradesh", 22.552, 75.765),
            ("fac-depalpur", "PHC Depalpur", "Depalpur", "Indore", "Madhya Pradesh", 22.846, 75.546),
            ("fac-hatod", "SHC Hatod", "Hatod", "Indore", "Madhya Pradesh", 22.796, 75.736),
        ]
        conn.executemany(
            "INSERT INTO facilities (id, name, block, district, state, lat, lon) VALUES (?, ?, ?, ?, ?, ?, ?)",
            facilities,
        )

        users = [
            (
                "usr-asha-1",
                "Sunita Verma (ASHA)",
                "9826011101",
                "asha@hemolens.in",
                hash_password("asha123"),
                "asha",
                "fac-sanwer",
                1,
                "2026-11-01T09:00:00Z",
            ),
            (
                "usr-sup-1",
                "Dr. Rajesh Sharma (MO)",
                "9826022202",
                "doctor@hemolens.in",
                hash_password("doctor123"),
                "supervisor",
                "fac-sanwer",
                1,
                "2026-11-01T09:00:00Z",
            ),
            (
                "usr-adm-1",
                "Priya Deshmukh (Admin)",
                "9826033303",
                "admin@hemolens.in",
                hash_password("admin123"),
                "admin",
                "fac-sanwer",
                1,
                "2026-11-01T09:00:00Z",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO users (id, full_name, phone, email, password_hash, role, facility_id, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            users,
        )

        repo_root = Path(__file__).resolve().parents[3]
        ocusense_meta_path = (
            repo_root / "ml" / "artifacts" / "model_store" / "ocusense-v1.0.0" / "metadata.json"
        )
        has_trained = ocusense_meta_path.exists()

        model_metrics = {
            "stage": "prototype-baseline",
            "segmentation_method": "CIELAB Redness + Anatomical Spatial Prior (U-Net placeholder)",
            "regressor": "Calibrated Erythema & CIELAB Feature Regressor (Hybrid CNN+GBM pending dataset training)",
            "conformal_confidence": 0.90,
            "target_mae_g_dl": 1.35,
            "target_roc_auc": 0.84,
            "note": "Prototype heuristics calibrated for structural demo; full training uses Eyes-defy-anemia & CP-AnemiC.",
        }
        model_meta = {
            "version": "hemolens-v0.1.0-prototype",
            "color_normalization": "Shades-of-Gray (Minkowski p=6)",
            "who_guideline": "WHO 2024 Haemoglobin Cutoffs",
            "abstain_max_interval_g_dl": 4.0,
        }
        conn.execute(
            """
            INSERT INTO model_versions (id, version, metrics_json, metadata_json, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "mv-010-proto",
                "hemolens-v0.1.0-prototype",
                json.dumps(model_metrics),
                json.dumps(model_meta),
                0 if has_trained else 1,
                "2026-11-01T09:00:00Z",
            ),
        )

        active_mv_id = "mv-010-proto"
        if has_trained:
            trained_meta = json.loads(ocusense_meta_path.read_text(encoding="utf-8"))
            trained_metrics = {
                "stage": "production-trained",
                "segmentation_method": "CompactUNet (Anemia-seg polygon dataset)",
                "regressor": "Hybrid HistGradientBoosting + ConjunctivaCNNRegressor (CP-AnemiC)",
                "conformal_confidence": 0.90,
                "conformal_q90_half_width": trained_meta.get("conformal", {}).get("q90_half_width"),
                "locked_test_metrics": trained_meta.get("locked_test_metrics", {}),
                "segmentation_metrics": trained_meta.get("segmentation_metrics", {}),
            }
            conn.execute(
                """
                INSERT INTO model_versions (id, version, metrics_json, metadata_json, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "mv-100-ocusense",
                    str(trained_meta.get("version", "ocusense-v1.0.0")),
                    json.dumps(trained_metrics),
                    json.dumps(trained_meta),
                    1,
                    "2026-12-07T09:00:00Z",
                ),
            )
            active_mv_id = "mv-100-ocusense"

        patients = [
            ("pat-demo-1", "IND-SNW-001", "DEMO Kavita Patel", 24.0, "F", 1, 2, "Kshipra", "fac-sanwer", "usr-asha-1", "2026-11-05T10:15:00Z", "2026-11-05T10:15:00Z"),
            ("pat-demo-2", "IND-SNW-002", "DEMO Ananya Solanki", 13.0, "F", 0, None, "Mangliya", "fac-sanwer", "usr-asha-1", "2026-11-06T11:20:00Z", "2026-11-06T11:20:00Z"),
            ("pat-demo-3", "IND-MHW-003", "DEMO Aarav Chouhan", 3.0, "M", 0, None, "Pigdamber", "fac-mhow", "usr-asha-1", "2026-11-07T09:45:00Z", "2026-11-07T09:45:00Z"),
            ("pat-demo-4", "IND-DPL-004", "DEMO Meera Rathore", 32.0, "F", 0, None, "Gautampura", "fac-depalpur", "usr-asha-1", "2026-11-08T14:10:00Z", "2026-11-08T14:10:00Z"),
            ("pat-demo-5", "IND-DPL-005", "DEMO Ramesh Patidar", 41.0, "M", 0, None, "Betma", "fac-depalpur", "usr-asha-1", "2026-11-09T16:00:00Z", "2026-11-09T16:00:00Z"),
            ("pat-demo-6", "IND-HTD-006", "DEMO Pooja Malviya", 27.0, "F", 0, None, "Hatod", "fac-hatod", "usr-asha-1", "2026-11-10T10:30:00Z", "2026-11-10T10:30:00Z"),
        ]
        conn.executemany(
            """
            INSERT INTO patients (id, patient_code, display_name, age_years, sex, is_pregnant, trimester, village, facility_id, created_by, consent_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            patients,
        )

        q_ok = json.dumps({"passed": True, "blur_score": 1120.5, "brightness_score": 166.2, "glare_ratio": 0.0, "roi_coverage": 0.064, "resolution_ok": True, "reasons": [], "warnings": []})
        q_bad = json.dumps({"passed": False, "blur_score": 0.34, "brightness_score": 38.2, "glare_ratio": 0.0, "roi_coverage": 0.064, "resolution_ok": True, "reasons": ["Image is too dark", "Image is blurry"], "warnings": []})
        feats_sample = json.dumps([
            {"name": "lab_a_mean", "label": "Conjunctival redness (CIELAB a*)", "value": 16.4, "effect": -0.26},
            {"name": "erythema_index", "label": "Erythema index log10(R/G)", "value": 0.088, "effect": -0.07},
        ])

        screenings = [
            ("scr-demo-01", "pat-demo-1", "usr-asha-1", active_mv_id, "completed", 10.1, 9.1, 11.1, 0.65, "mild", 10.5, 1, "auto_hybrid_roi", q_ok, feats_sample, 22.971, 75.831, "demo_preset:mild_anemia", "demo_preset:mild_anemia", "demo_preset:mild_anemia", None, 185, "2026-11-05T10:20:00Z", "2026-11-05T10:20:00Z"),
            ("scr-demo-02", "pat-demo-1", "usr-asha-1", active_mv_id, "completed", 11.2, 10.2, 12.2, 0.25, "normal", 10.5, 0, "auto_hybrid_roi", q_ok, feats_sample, 22.976, 75.829, "demo_preset:healthy", "demo_preset:healthy", "demo_preset:healthy", None, 178, "2026-11-15T11:00:00Z", "2026-11-15T11:00:00Z"),
            ("scr-demo-03", "pat-demo-2", "usr-asha-1", active_mv_id, "completed", 11.1, 10.1, 12.1, 0.79, "mild", 12.0, 1, "auto_hybrid_roi", q_ok, feats_sample, 22.968, 75.820, "demo_preset:mild_anemia", "demo_preset:mild_anemia", "demo_preset:mild_anemia", None, 192, "2026-11-06T11:25:00Z", "2026-11-06T11:25:00Z"),
            ("scr-demo-04", "pat-demo-3", "usr-asha-1", active_mv_id, "completed", 9.1, 8.1, 10.1, 0.94, "moderate", 11.0, 0, "auto_hybrid_roi", q_ok, feats_sample, 22.556, 75.768, "demo_preset:mild_anemia", "demo_preset:mild_anemia", "demo_preset:mild_anemia", None, 180, "2026-11-07T09:50:00Z", "2026-11-07T09:50:00Z"),
            ("scr-demo-05", "pat-demo-3", "usr-asha-1", active_mv_id, "rejected_quality", None, None, None, None, "unknown", None, 0, "auto_hybrid_roi", q_bad, "[]", 22.551, 75.761, "demo_preset:blurry_bad", None, None, None, 48, "2026-11-07T09:47:00Z", "2026-11-07T09:47:00Z"),
            ("scr-demo-06", "pat-demo-4", "usr-asha-1", active_mv_id, "completed", 7.4, 6.4, 8.4, 0.99, "severe", 12.0, 0, "auto_hybrid_roi", q_ok, feats_sample, 22.849, 75.548, "demo_preset:severe_anemia", "demo_preset:severe_anemia", "demo_preset:severe_anemia", None, 175, "2026-11-08T14:15:00Z", "2026-11-08T14:15:00Z"),
            ("scr-demo-07", "pat-demo-4", "usr-asha-1", active_mv_id, "completed", 9.6, 8.6, 10.6, 0.97, "moderate", 12.0, 0, "auto_hybrid_roi", q_ok, feats_sample, 22.842, 75.541, "demo_preset:severe_anemia", "demo_preset:severe_anemia", "demo_preset:severe_anemia", None, 182, "2026-11-16T10:10:00Z", "2026-11-16T10:10:00Z"),
            ("scr-demo-08", "pat-demo-5", "usr-asha-1", active_mv_id, "completed", 14.3, 13.3, 15.3, 0.12, "normal", 13.0, 0, "auto_hybrid_roi", q_ok, feats_sample, 22.838, 75.555, "demo_preset:healthy", "demo_preset:healthy", "demo_preset:healthy", None, 169, "2026-11-09T16:05:00Z", "2026-11-09T16:05:00Z"),
            ("scr-demo-09", "pat-demo-6", "usr-asha-1", active_mv_id, "completed", 11.4, 10.4, 12.4, 0.71, "mild", 12.0, 1, "auto_hybrid_roi", q_ok, feats_sample, 22.799, 75.738, "demo_preset:mild_anemia", "demo_preset:mild_anemia", "demo_preset:mild_anemia", None, 190, "2026-11-10T10:35:00Z", "2026-11-10T10:35:00Z"),
            ("scr-demo-10", "pat-demo-6", "usr-asha-1", active_mv_id, "completed", 13.6, 12.6, 14.6, 0.08, "normal", 12.0, 0, "auto_hybrid_roi", q_ok, feats_sample, 22.793, 75.733, "demo_preset:healthy", "demo_preset:healthy", "demo_preset:healthy", None, 168, "2026-11-17T09:15:00Z", "2026-11-17T09:15:00Z"),
        ]
        conn.executemany(
            """
            INSERT INTO screenings (
                id, patient_id, performed_by, model_version_id, status,
                hb_pred, hb_low, hb_high, anemia_prob, severity, threshold_used, borderline,
                roi_source, quality_json, top_features_json, lat, lon,
                original_key, roi_key, heatmap_key, report_key, latency_ms, captured_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            screenings,
        )

        reviews = [
            ("rev-demo-1", "scr-demo-01", "usr-sup-1", 10.4, "agree", "Confirmed mild pregnancy anaemia via digital hemoglobinometer; IFA started.", "2026-11-06T12:00:00Z"),
            ("rev-demo-2", "scr-demo-04", "usr-sup-1", 8.7, "refer", "Confirmed moderate pediatric anaemia via CBC; referred to CHC nutrition clinic.", "2026-11-08T10:00:00Z"),
            ("rev-demo-3", "scr-demo-06", "usr-sup-1", 7.1, "refer", "Urgent CBC confirmed 7.1 g/dL. Referred to District Hospital Indore.", "2026-11-09T09:30:00Z"),
            ("rev-demo-4", "scr-demo-08", "usr-sup-1", 14.0, "agree", "Routine check confirmed normal Hb.", "2026-11-10T11:00:00Z"),
        ]
        conn.executemany(
            """
            INSERT INTO reviews (id, screening_id, reviewer_id, lab_hb, decision, remark, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            reviews,
        )
        conn.commit()
    finally:
        conn.close()
