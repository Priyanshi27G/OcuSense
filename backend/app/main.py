"""HemoLens HTTP API application (zero-external-framework stdlib server + hemolens_core)."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, unquote
import uuid

import numpy as np
from PIL import Image
import yaml

# Ensure ml/src and backend are importable regardless of current working directory
_REPO_ROOT = Path(__file__).resolve().parents[2]
_ML_SRC = _REPO_ROOT / "ml" / "src"
_BACKEND_DIR = _REPO_ROOT / "backend"
for _p in (str(_ML_SRC), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.core.security import create_access_token, decode_access_token, verify_password  # noqa: E402
from app.db.database import get_connection, init_db, seed_demo_data  # noqa: E402
from app.services.report_service import generate_screening_pdf  # noqa: E402
from hemolens_core import (  # noqa: E402
    __version__ as CORE_VERSION,
    assess_image_quality,
    generate_synthetic_eye_image,
    run_inference_pipeline,
    segment_conjunctiva,
)
from hemolens_core.cam import generate_cam_overlay  # noqa: E402
from hemolens_core.severity import load_who_thresholds  # noqa: E402


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _decode_base64_image(data_str: str) -> Image.Image:
    raw_b64 = data_str.strip()
    if raw_b64.startswith("data:") and "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    img_bytes = base64.b64decode(raw_b64, validate=True)
    if len(img_bytes) > 10 * 1024 * 1024:
        raise ValueError("Image exceeds 10 MB maximum upload limit")
    img = Image.open(io.BytesIO(img_bytes))
    img.load()
    return img


_SAMPLES_DIR = _BACKEND_DIR / "app" / "assets" / "samples"
_CLINICAL_SAMPLE_FILES = {
    "clinical_anemic": "clinical_anemic.png",
    "clinical_normal": "clinical_normal.png",
    "clinical_fulleye": "clinical_fulleye.jpg",
}


def _load_sample_preset_image(preset: str) -> Image.Image:
    """Load a clinical held-out test sample or synthetic preset image."""
    clean = str(preset).strip()
    if clean in _CLINICAL_SAMPLE_FILES:
        sample_path = _SAMPLES_DIR / _CLINICAL_SAMPLE_FILES[clean]
        if sample_path.exists():
            img = Image.open(sample_path)
            img.load()
            return img
    return generate_synthetic_eye_image(clean)


class HemoLensApplication:
    """Framework-agnostic request router and service orchestrator for HemoLens."""

    def __init__(
        self,
        db_path: str | None = None,
        storage_dir: str | None = None,
        frontend_dir: str | None = None,
    ) -> None:
        self.db_path = db_path or os.environ.get("HEMOLENS_DB_PATH") or str(
            _BACKEND_DIR / "data" / "hemolens.db"
        )
        self.storage_dir = Path(
            storage_dir
            or os.environ.get("STORAGE_LOCAL_DIR")
            or str(_BACKEND_DIR / "data" / "storage")
        )
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.frontend_dir = Path(frontend_dir or str(_REPO_ROOT / "frontend" / "dist"))
        self.public_dir = _REPO_ROOT / "frontend" / "public"

        advice_path = _BACKEND_DIR / "app" / "assets" / "diet_advice.yaml"
        with advice_path.open("r", encoding="utf-8") as fh:
            self.diet_advice: dict = yaml.safe_load(fh)

        init_db(self.db_path)
        seed_demo_data(self.db_path)

    def _cors_headers(self) -> dict[str, str]:
        return {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, PATCH, OPTIONS",
            "Access-Control-Allow-Headers": "Authorization, Content-Type",
        }

    def _json_response(self, status: int, payload: dict | list) -> tuple[int, dict[str, str], bytes]:
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "no-store",
            **self._cors_headers(),
        }
        return status, headers, json.dumps(payload).encode("utf-8")

    def _error_response(
        self, status: int, code: str, message: str, details: dict | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        return self._json_response(
            status,
            {
                "error": {
                    "code": code,
                    "message": message,
                    "details": details or {},
                    "request_id": uuid.uuid4().hex[:10],
                }
            },
        )

    def _parse_json_body(self, body_bytes: bytes) -> dict:
        if not body_bytes:
            return {}
        data = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def _authenticate(
        self, headers: dict[str, str], query_params: dict[str, list[str]]
    ) -> dict | None:
        auth_header = headers.get("authorization") or headers.get("Authorization") or ""
        token = ""
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        elif "token" in query_params and query_params["token"]:
            token = query_params["token"][0].strip()

        if not token:
            return None
        claims = decode_access_token(token)
        if not claims or not claims.get("sub"):
            return None

        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                """
                SELECT u.id, u.full_name, u.phone, u.email, u.role, u.facility_id, u.is_active,
                       f.name AS facility_name, f.block AS facility_block
                FROM users u
                JOIN facilities f ON f.id = u.facility_id
                WHERE u.id = ? AND u.is_active = 1
                """,
                (claims["sub"],),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def _write_audit(
        self, user_id: str | None, action: str, entity: str, entity_id: str | None, ip: str
    ) -> None:
        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO audit_logs (user_id, action, entity, entity_id, ip, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, action, entity, entity_id, ip, _utc_now_iso()),
            )
            conn.commit()
        finally:
            conn.close()

    def _load_input_image(self, data: dict) -> Image.Image:
        preset = data.get("sample_preset")
        image_b64 = data.get("image_base64")
        if preset:
            return _load_sample_preset_image(str(preset))
        if image_b64:
            return _decode_base64_image(str(image_b64))
        raise ValueError("Provide either 'image_base64' or 'sample_preset'")

    def _format_screening_row(self, row: dict, include_advice: bool = True) -> dict:
        quality = json.loads(row["quality_json"]) if row.get("quality_json") else {}
        top_features = json.loads(row["top_features_json"]) if row.get("top_features_json") else []
        sev_level = row.get("severity") or "unknown"

        payload = {
            "screening_id": row["id"],
            "patient_id": row["patient_id"],
            "patient_code": row.get("patient_code"),
            "patient_name": row.get("patient_name"),
            "age_years": row.get("age_years"),
            "sex": row.get("sex"),
            "is_pregnant": bool(row.get("is_pregnant")) if row.get("is_pregnant") is not None else False,
            "village": row.get("village"),
            "facility_id": row.get("facility_id"),
            "facility_name": row.get("facility_name"),
            "status": row["status"],
            "hb_estimate": row["hb_pred"],
            "hb_interval": (
                {"low": row["hb_low"], "high": row["hb_high"], "confidence": 0.90}
                if row["hb_pred"] is not None
                else None
            ),
            "anemia_probability": row["anemia_prob"],
            "severity": (
                {
                    "level": sev_level,
                    "threshold_used": row["threshold_used"],
                    "borderline": bool(row["borderline"]),
                    "group_label": row.get("group_label", ""),
                }
                if row["hb_pred"] is not None
                else None
            ),
            "quality": quality,
            "roi_source": row["roi_source"],
            "explanation": {"top_features": top_features},
            "images": {
                "original_url": f"/api/v1/screenings/{row['id']}/images/original",
                "roi_url": f"/api/v1/screenings/{row['id']}/images/roi" if row.get("roi_key") else None,
                "heatmap_url": f"/api/v1/screenings/{row['id']}/images/heatmap" if row.get("heatmap_key") else None,
            },
            "report_pdf_url": f"/api/v1/screenings/{row['id']}/report.pdf",
            "lat": row.get("lat"),
            "lon": row.get("lon"),
            "model_version": row.get("model_version") or "hemolens-v0.1.0-prototype",
            "latency_ms": row.get("latency_ms", 0),
            "captured_at": row["captured_at"],
            "created_at": row["created_at"],
            "latest_review": (
                {
                    "lab_hb": row.get("review_lab_hb"),
                    "decision": row.get("review_decision"),
                    "remark": row.get("review_remark"),
                    "reviewed_at": row.get("review_created_at"),
                }
                if row.get("review_decision")
                else None
            ),
            "disclaimer": "Screening estimate only. Not a diagnosis. Confirm with a laboratory blood test.",
        }
        if include_advice and sev_level in self.diet_advice:
            payload["advice"] = self.diet_advice[sev_level]
        return payload

    def handle_request(
        self,
        method: str,
        path: str,
        query_params: dict[str, list[str]] | None = None,
        headers: dict[str, str] | None = None,
        body_bytes: bytes = b"",
        client_ip: str = "127.0.0.1",
    ) -> tuple[int, dict[str, str], bytes]:
        """Dispatch an HTTP request and return (status_code, response_headers, body_bytes)."""
        method = method.upper()
        query_params = query_params or {}
        headers_norm = {k.lower(): v for k, v in (headers or {}).items()}
        clean_path = unquote(path.rstrip("/") or "/")

        if method == "OPTIONS":
            return 204, self._cors_headers(), b""

        # Static frontend assets & PWA manifest
        if method == "GET" and clean_path in {"/", "/index.html"}:
            index_file = self.frontend_dir / "index.html"
            if not index_file.exists():
                return self._error_response(404, "FRONTEND_MISSING", "Frontend build not found")
            return (
                200,
                {"Content-Type": "text/html; charset=utf-8", **self._cors_headers()},
                index_file.read_bytes(),
            )

        if method == "GET" and clean_path in {"/manifest.webmanifest", "/sw.js", "/registerSW.js"}:
            target = self.frontend_dir / clean_path.lstrip("/")
            if not target.exists() and clean_path == "/manifest.webmanifest":
                target = self.public_dir / "manifest.webmanifest"
            if target.exists():
                ctype = (
                    "application/manifest+json"
                    if clean_path.endswith(".webmanifest")
                    else "application/javascript; charset=utf-8"
                )
                return 200, {"Content-Type": ctype, **self._cors_headers()}, target.read_bytes()

        if method == "GET" and (
            clean_path.startswith("/assets/")
            or clean_path.startswith("/models/")
            or clean_path.startswith("/samples/")
        ):
            rel = clean_path.lstrip("/")
            asset_file = (self.frontend_dir / rel).resolve()
            if asset_file.exists() and asset_file.is_file() and str(asset_file).startswith(str(self.frontend_dir.resolve())):
                ext = asset_file.suffix.lower()
                ctypes = {
                    ".js": "application/javascript; charset=utf-8",
                    ".css": "text/css; charset=utf-8",
                    ".svg": "image/svg+xml",
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".woff2": "font/woff2",
                    ".json": "application/json",
                    ".bin": "application/octet-stream",
                }
                return 200, {"Content-Type": ctypes.get(ext, "application/octet-stream"), **self._cors_headers()}, asset_file.read_bytes()

        # Public health & sample endpoints
        if method == "GET" and clean_path == "/api/v1/health":
            return self._json_response(
                200,
                {"status": "ok", "service": "ocusense-api", "core_version": CORE_VERSION},
            )

        if method == "GET" and clean_path == "/api/v1/ready":
            conn = get_connection(self.db_path)
            try:
                mv = conn.execute(
                    "SELECT version FROM model_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                return self._json_response(
                    200,
                    {"ready": True, "model_version": mv["version"] if mv else "unknown"},
                )
            finally:
                conn.close()

        if method == "GET" and clean_path == "/api/v1/samples":
            meta_file = _SAMPLES_DIR / "samples_meta.json"
            clinical = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            items = []
            for key, info in clinical.items():
                items.append({"preset": key, "kind": "clinical", **info})
            for syn_key, syn_lbl in [
                ("healthy", "Synthetic QA Preset — Normal Hb"),
                ("mild_anemia", "Synthetic QA Preset — Mild Anaemia"),
                ("severe_anemia", "Synthetic QA Preset — Severe Anaemia"),
                ("blurry_bad", "Synthetic QA Preset — Blurry / Dark Rejection"),
            ]:
                items.append({"preset": syn_key, "kind": "synthetic", "title": syn_lbl})
            return self._json_response(200, {"items": items})

        m_sample = re.fullmatch(r"/api/v1/samples/([a-zA-Z0-9_]+)\.(png|jpg)", clean_path)
        if method == "GET" and m_sample:
            preset = m_sample.group(1)
            try:
                img = _load_sample_preset_image(preset)
                return (
                    200,
                    {"Content-Type": "image/png", **self._cors_headers()},
                    _pil_to_png_bytes(img),
                )
            except ValueError as exc:
                return self._error_response(404, "SAMPLE_NOT_FOUND", str(exc))

        if method == "POST" and clean_path == "/api/v1/auth/login":
            try:
                data = self._parse_json_body(body_bytes)
            except (ValueError, json.JSONDecodeError) as exc:
                return self._error_response(400, "INVALID_JSON", str(exc))

            identifier = str(data.get("email") or data.get("identifier") or "").strip().lower()
            password = str(data.get("password") or "")
            if not identifier or not password:
                return self._error_response(400, "MISSING_CREDENTIALS", "Email/phone and password required")

            conn = get_connection(self.db_path)
            try:
                row = conn.execute(
                    """
                    SELECT u.*, f.name AS facility_name, f.block AS facility_block, f.lat AS facility_lat, f.lon AS facility_lon
                    FROM users u
                    JOIN facilities f ON f.id = u.facility_id
                    WHERE (LOWER(u.email) = ? OR u.phone = ?) AND u.is_active = 1
                    """,
                    (identifier, identifier),
                ).fetchone()
            finally:
                conn.close()

            if not row or not verify_password(password, row["password_hash"]):
                return self._error_response(401, "INVALID_CREDENTIALS", "Invalid credentials")

            token = create_access_token({"sub": row["id"], "role": row["role"], "facility_id": row["facility_id"]})
            self._write_audit(row["id"], "LOGIN", "user", row["id"], client_ip)
            return self._json_response(
                200,
                {
                    "access_token": token,
                    "token_type": "bearer",
                    "user": {
                        "id": row["id"],
                        "full_name": row["full_name"],
                        "email": row["email"],
                        "phone": row["phone"],
                        "role": row["role"],
                        "facility_id": row["facility_id"],
                        "facility_name": row["facility_name"],
                        "facility_lat": row["facility_lat"],
                        "facility_lon": row["facility_lon"],
                    },
                },
            )

        # Authenticate protected routes
        user = self._authenticate(headers_norm, query_params)
        if not user:
            return self._error_response(401, "UNAUTHORIZED", "Valid Bearer token required")

        if method == "GET" and clean_path == "/api/v1/auth/me":
            return self._json_response(200, {"user": user})

        if method == "GET" and clean_path == "/api/v1/facilities":
            conn = get_connection(self.db_path)
            try:
                rows = conn.execute("SELECT * FROM facilities ORDER BY name").fetchall()
                return self._json_response(200, {"items": [dict(r) for r in rows]})
            finally:
                conn.close()

        if method == "GET" and clean_path == "/api/v1/models":
            conn = get_connection(self.db_path)
            try:
                mvs = conn.execute("SELECT * FROM model_versions ORDER BY is_active DESC, created_at DESC").fetchall()
                items = [
                    {
                        "id": mv["id"],
                        "version": mv["version"],
                        "is_active": bool(mv["is_active"]),
                        "metrics": json.loads(mv["metrics_json"]),
                        "metadata": json.loads(mv["metadata_json"]),
                        "created_at": mv["created_at"],
                    }
                    for mv in mvs
                ]
                return self._json_response(200, {"items": items, "who_thresholds": load_who_thresholds()})
            finally:
                conn.close()

        if method == "GET" and clean_path == "/api/v1/models/active":
            conn = get_connection(self.db_path)
            try:
                mv = conn.execute(
                    "SELECT * FROM model_versions WHERE is_active = 1 LIMIT 1"
                ).fetchone()
                if not mv:
                    return self._error_response(404, "MODEL_NOT_FOUND", "No active model found")
                return self._json_response(
                    200,
                    {
                        "id": mv["id"],
                        "version": mv["version"],
                        "metrics": json.loads(mv["metrics_json"]),
                        "metadata": json.loads(mv["metadata_json"]),
                        "who_thresholds": load_who_thresholds(),
                        "created_at": mv["created_at"],
                    },
                )
            finally:
                conn.close()

        if method == "GET" and clean_path == "/api/v1/users":
            if user["role"] not in {"admin", "supervisor"}:
                return self._error_response(403, "FORBIDDEN", "Supervisor or Admin role required")
            conn = get_connection(self.db_path)
            try:
                rows = conn.execute(
                    """
                    SELECT u.id, u.full_name, u.phone, u.email, u.role, u.facility_id, u.is_active, u.created_at,
                           f.name AS facility_name
                    FROM users u JOIN facilities f ON f.id = u.facility_id
                    ORDER BY u.role, u.full_name
                    """
                ).fetchall()
                return self._json_response(200, {"items": [dict(r) for r in rows]})
            finally:
                conn.close()

        if method == "GET" and clean_path == "/api/v1/audit-logs":
            if user["role"] != "admin":
                return self._error_response(403, "FORBIDDEN", "Admin role required")
            conn = get_connection(self.db_path)
            try:
                rows = conn.execute(
                    """
                    SELECT a.*, u.full_name AS user_name, u.role AS user_role
                    FROM audit_logs a LEFT JOIN users u ON u.id = a.user_id
                    ORDER BY a.id DESC LIMIT 50
                    """
                ).fetchall()
                return self._json_response(200, {"items": [dict(r) for r in rows]})
            finally:
                conn.close()

        # Patients endpoints
        if method == "GET" and clean_path == "/api/v1/patients":
            search = (query_params.get("search") or [""])[0].strip()
            conn = get_connection(self.db_path)
            try:
                sql = """
                    SELECT p.*, f.name AS facility_name
                    FROM patients p JOIN facilities f ON f.id = p.facility_id
                    WHERE 1=1
                """
                params: list = []
                if user["role"] == "asha":
                    sql += " AND p.facility_id = ?"
                    params.append(user["facility_id"])
                if search:
                    sql += " AND (LOWER(p.patient_code) LIKE ? OR LOWER(COALESCE(p.display_name,'')) LIKE ? OR LOWER(p.village) LIKE ?)"
                    like = f"%{search.lower()}%"
                    params.extend([like, like, like])
                sql += " ORDER BY p.created_at DESC"
                rows = conn.execute(sql, params).fetchall()
                return self._json_response(200, {"items": [dict(r) for r in rows], "total": len(rows)})
            finally:
                conn.close()

        if method == "POST" and clean_path == "/api/v1/patients":
            try:
                data = self._parse_json_body(body_bytes)
            except (ValueError, json.JSONDecodeError) as exc:
                return self._error_response(400, "INVALID_JSON", str(exc))

            if not data.get("consent"):
                return self._error_response(400, "CONSENT_REQUIRED", "Patient consent is mandatory before registration")

            try:
                age_years = float(data["age_years"])
                sex = str(data["sex"]).strip().upper()
                village = str(data["village"]).strip()
            except (KeyError, TypeError, ValueError):
                return self._error_response(400, "VALIDATION_ERROR", "age_years, sex, and village are required")

            if age_years < 0.5 or age_years > 120:
                return self._error_response(400, "VALIDATION_ERROR", "age_years must be between 0.5 and 120")
            if sex not in {"F", "M", "O"}:
                return self._error_response(400, "VALIDATION_ERROR", "sex must be F, M, or O")
            if not village:
                return self._error_response(400, "VALIDATION_ERROR", "village cannot be empty")

            is_pregnant = 1 if (data.get("is_pregnant") and sex == "F") else 0
            trimester = int(data["trimester"]) if is_pregnant and data.get("trimester") else None
            facility_id = user["facility_id"] if user["role"] == "asha" else str(data.get("facility_id") or user["facility_id"])
            patient_id = f"pat-{uuid.uuid4().hex[:10]}"
            patient_code = str(data.get("patient_code") or f"IND-{uuid.uuid4().hex[:6].upper()}").strip()
            display_name = str(data.get("display_name") or "").strip() or None
            now_iso = _utc_now_iso()

            conn = get_connection(self.db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO patients (
                        id, patient_code, display_name, age_years, sex, is_pregnant, trimester,
                        village, facility_id, created_by, consent_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        patient_id,
                        patient_code,
                        display_name,
                        age_years,
                        sex,
                        is_pregnant,
                        trimester,
                        village,
                        facility_id,
                        user["id"],
                        now_iso,
                        now_iso,
                    ),
                )
                conn.commit()
                created = dict(
                    conn.execute(
                        "SELECT p.*, f.name AS facility_name FROM patients p JOIN facilities f ON f.id = p.facility_id WHERE p.id = ?",
                        (patient_id,),
                    ).fetchone()
                )
            finally:
                conn.close()

            self._write_audit(user["id"], "CREATE", "patient", patient_id, client_ip)
            return self._json_response(201, created)

        m_pat = re.fullmatch(r"/api/v1/patients/([^/]+)", clean_path)
        if method == "GET" and m_pat:
            pid = m_pat.group(1)
            conn = get_connection(self.db_path)
            try:
                row = conn.execute(
                    "SELECT p.*, f.name AS facility_name FROM patients p JOIN facilities f ON f.id = p.facility_id WHERE p.id = ?",
                    (pid,),
                ).fetchone()
                if not row:
                    return self._error_response(404, "PATIENT_NOT_FOUND", "Patient not found")
                if user["role"] == "asha" and row["facility_id"] != user["facility_id"]:
                    return self._error_response(403, "FORBIDDEN", "Cannot access patient outside facility")
                return self._json_response(200, dict(row))
            finally:
                conn.close()

        m_pat_trends = re.fullmatch(r"/api/v1/patients/([^/]+)/trends", clean_path)
        if method == "GET" and m_pat_trends:
            pid = m_pat_trends.group(1)
            conn = get_connection(self.db_path)
            try:
                pat = conn.execute("SELECT facility_id, patient_code, age_years, sex, is_pregnant FROM patients WHERE id = ?", (pid,)).fetchone()
                if not pat:
                    return self._error_response(404, "PATIENT_NOT_FOUND", "Patient not found")
                if user["role"] == "asha" and pat["facility_id"] != user["facility_id"]:
                    return self._error_response(403, "FORBIDDEN", "Cannot access patient outside facility")
                rows = conn.execute(
                    """
                    SELECT id AS screening_id, captured_at, status, hb_pred, hb_low, hb_high, severity, borderline
                    FROM screenings
                    WHERE patient_id = ? AND hb_pred IS NOT NULL
                    ORDER BY captured_at ASC
                    """,
                    (pid,),
                ).fetchall()
                return self._json_response(
                    200,
                    {
                        "patient_id": pid,
                        "patient_code": pat["patient_code"],
                        "points": [dict(r) for r in rows],
                    },
                )
            finally:
                conn.close()

        m_pat_scr = re.fullmatch(r"/api/v1/patients/([^/]+)/screenings", clean_path)
        if method == "GET" and m_pat_scr:
            pid = m_pat_scr.group(1)
            conn = get_connection(self.db_path)
            try:
                pat = conn.execute("SELECT facility_id FROM patients WHERE id = ?", (pid,)).fetchone()
                if not pat:
                    return self._error_response(404, "PATIENT_NOT_FOUND", "Patient not found")
                if user["role"] == "asha" and pat["facility_id"] != user["facility_id"]:
                    return self._error_response(403, "FORBIDDEN", "Cannot access patient outside facility")
                rows = conn.execute(
                    """
                    SELECT s.*, p.patient_code, p.display_name AS patient_name, p.age_years, p.sex, p.is_pregnant, p.village, p.facility_id,
                           f.name AS facility_name, mv.version AS model_version
                    FROM screenings s
                    JOIN patients p ON p.id = s.patient_id
                    JOIN facilities f ON f.id = p.facility_id
                    JOIN model_versions mv ON mv.id = s.model_version_id
                    WHERE s.patient_id = ?
                    ORDER BY s.captured_at ASC
                    """,
                    (pid,),
                ).fetchall()
                return self._json_response(200, {"items": [self._format_screening_row(dict(r), include_advice=False) for r in rows]})
            finally:
                conn.close()

        # Pre-check quality gate endpoint
        if method == "POST" and clean_path == "/api/v1/quality/check":
            try:
                data = self._parse_json_body(body_bytes)
                img = self._load_input_image(data)
            except (ValueError, json.JSONDecodeError, OSError) as exc:
                return self._error_response(400, "INVALID_IMAGE", str(exc))

            img_rgb = np.array(img.convert("RGB"), dtype=np.uint8)
            seg = segment_conjunctiva(img_rgb)
            quality = assess_image_quality(img_rgb, seg.mask)
            return self._json_response(
                200,
                {
                    "quality": quality.to_dict(),
                    "roi_coverage": seg.coverage,
                    "roi_confidence": seg.confidence,
                },
            )

        # Create screening & run inference pipeline
        if method == "POST" and clean_path == "/api/v1/screenings":
            try:
                data = self._parse_json_body(body_bytes)
                patient_id = str(data["patient_id"]).strip()
                img = self._load_input_image(data)
            except (KeyError, ValueError, json.JSONDecodeError, OSError) as exc:
                return self._error_response(400, "INVALID_REQUEST", str(exc))

            manual_bbox_raw = data.get("manual_bbox")
            manual_bbox = None
            if isinstance(manual_bbox_raw, list) and len(manual_bbox_raw) == 4:
                manual_bbox = tuple(int(v) for v in manual_bbox_raw)  # type: ignore[assignment]

            conn = get_connection(self.db_path)
            try:
                pat = conn.execute(
                    """
                    SELECT p.*, f.name AS facility_name, f.lat AS facility_lat, f.lon AS facility_lon
                    FROM patients p JOIN facilities f ON f.id = p.facility_id
                    WHERE p.id = ?
                    """,
                    (patient_id,),
                ).fetchone()
                if not pat:
                    return self._error_response(404, "PATIENT_NOT_FOUND", "Patient not found")
                if user["role"] == "asha" and pat["facility_id"] != user["facility_id"]:
                    return self._error_response(403, "FORBIDDEN", "Cannot screen patient outside facility")
                mv = conn.execute("SELECT id, version FROM model_versions WHERE is_active = 1 LIMIT 1").fetchone()
                mv_id = mv["id"] if mv else "mv-010-proto"
            finally:
                conn.close()

            result, images = run_inference_pipeline(
                image_pil=img,
                age_years=float(pat["age_years"]),
                sex=str(pat["sex"]),
                is_pregnant=bool(pat["is_pregnant"]),
                trimester=pat["trimester"],
                manual_bbox=manual_bbox,
            )

            screening_id = f"scr-{uuid.uuid4().hex[:12]}"
            scr_dir = self.storage_dir / screening_id
            scr_dir.mkdir(parents=True, exist_ok=True)

            orig_key = f"{screening_id}/original.png"
            roi_key = None
            heatmap_key = None

            if "original" in images:
                images["original"].save(self.storage_dir / orig_key, format="PNG")
            else:
                img.convert("RGB").save(self.storage_dir / orig_key, format="PNG")

            if "roi" in images:
                roi_key = f"{screening_id}/roi.png"
                images["roi"].save(self.storage_dir / roi_key, format="PNG")
            if "heatmap" in images:
                heatmap_key = f"{screening_id}/heatmap.png"
                images["heatmap"].save(self.storage_dir / heatmap_key, format="PNG")

            lat = float(data["lat"]) if data.get("lat") is not None else float(pat["facility_lat"])
            lon = float(data["lon"]) if data.get("lon") is not None else float(pat["facility_lon"])
            now_iso = _utc_now_iso()
            captured_at = str(data.get("captured_at") or now_iso)

            sev = result.get("severity") or {}
            interval = result.get("hb_interval") or {}
            top_feats = (result.get("explanation") or {}).get("top_features", [])

            conn = get_connection(self.db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO screenings (
                        id, patient_id, performed_by, model_version_id, status,
                        hb_pred, hb_low, hb_high, anemia_prob, severity, threshold_used, borderline,
                        roi_source, quality_json, top_features_json, lat, lon,
                        original_key, roi_key, heatmap_key, report_key, latency_ms, captured_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        screening_id,
                        patient_id,
                        user["id"],
                        mv_id,
                        result["status"],
                        result.get("hb_estimate"),
                        interval.get("low"),
                        interval.get("high"),
                        result.get("anemia_probability"),
                        sev.get("level", "unknown"),
                        sev.get("threshold_used"),
                        1 if sev.get("borderline") else 0,
                        result.get("roi_source", "auto_hybrid_roi"),
                        json.dumps(result["quality"]),
                        json.dumps(top_feats),
                        lat,
                        lon,
                        orig_key,
                        roi_key,
                        heatmap_key,
                        None,
                        result.get("latency_ms", 0),
                        captured_at,
                        now_iso,
                    ),
                )
                conn.commit()
                saved = dict(
                    conn.execute(
                        """
                        SELECT s.*, p.patient_code, p.display_name AS patient_name, p.age_years, p.sex, p.is_pregnant, p.village, p.facility_id,
                               f.name AS facility_name, mv.version AS model_version
                        FROM screenings s
                        JOIN patients p ON p.id = s.patient_id
                        JOIN facilities f ON f.id = p.facility_id
                        JOIN model_versions mv ON mv.id = s.model_version_id
                        WHERE s.id = ?
                        """,
                        (screening_id,),
                    ).fetchone()
                )
            finally:
                conn.close()

            self._write_audit(user["id"], "CREATE", "screening", screening_id, client_ip)
            formatted = self._format_screening_row(saved, include_advice=True)
            if formatted["severity"] and sev.get("group_label"):
                formatted["severity"]["group_label"] = sev["group_label"]

            if result["status"] == "rejected_quality":
                return self._json_response(422, formatted)
            return self._json_response(201, formatted)

        if method == "GET" and clean_path == "/api/v1/screenings":
            severity_filter = (query_params.get("severity") or [""])[0].strip()
            status_filter = (query_params.get("status") or [""])[0].strip()
            facility_filter = (query_params.get("facility_id") or [""])[0].strip()

            conn = get_connection(self.db_path)
            try:
                sql = """
                    SELECT s.*, p.patient_code, p.display_name AS patient_name, p.age_years, p.sex, p.is_pregnant, p.village, p.facility_id,
                           f.name AS facility_name, mv.version AS model_version,
                           r.lab_hb AS review_lab_hb, r.decision AS review_decision, r.remark AS review_remark, r.created_at AS review_created_at
                    FROM screenings s
                    JOIN patients p ON p.id = s.patient_id
                    JOIN facilities f ON f.id = p.facility_id
                    JOIN model_versions mv ON mv.id = s.model_version_id
                    LEFT JOIN reviews r ON r.id = (
                        SELECT r2.id FROM reviews r2 WHERE r2.screening_id = s.id ORDER BY r2.created_at DESC LIMIT 1
                    )
                    WHERE 1=1
                """
                params: list = []
                if user["role"] == "asha":
                    sql += " AND p.facility_id = ?"
                    params.append(user["facility_id"])
                if severity_filter:
                    sql += " AND s.severity = ?"
                    params.append(severity_filter)
                if status_filter:
                    sql += " AND s.status = ?"
                    params.append(status_filter)
                if facility_filter:
                    sql += " AND p.facility_id = ?"
                    params.append(facility_filter)
                sql += " ORDER BY s.captured_at DESC"
                rows = conn.execute(sql, params).fetchall()
                items = [self._format_screening_row(dict(r), include_advice=False) for r in rows]
                return self._json_response(200, {"items": items, "total": len(items)})
            finally:
                conn.close()

        m_scr = re.fullmatch(r"/api/v1/screenings/([^/]+)", clean_path)
        if method == "GET" and m_scr:
            sid = m_scr.group(1)
            conn = get_connection(self.db_path)
            try:
                row = conn.execute(
                    """
                    SELECT s.*, p.patient_code, p.display_name AS patient_name, p.age_years, p.sex, p.is_pregnant, p.village, p.facility_id,
                           f.name AS facility_name, mv.version AS model_version,
                           r.lab_hb AS review_lab_hb, r.decision AS review_decision, r.remark AS review_remark, r.created_at AS review_created_at
                    FROM screenings s
                    JOIN patients p ON p.id = s.patient_id
                    JOIN facilities f ON f.id = p.facility_id
                    JOIN model_versions mv ON mv.id = s.model_version_id
                    LEFT JOIN reviews r ON r.id = (
                        SELECT r2.id FROM reviews r2 WHERE r2.screening_id = s.id ORDER BY r2.created_at DESC LIMIT 1
                    )
                    WHERE s.id = ?
                    """,
                    (sid,),
                ).fetchone()
                if not row:
                    return self._error_response(404, "SCREENING_NOT_FOUND", "Screening not found")
                if user["role"] == "asha" and row["facility_id"] != user["facility_id"]:
                    return self._error_response(403, "FORBIDDEN", "Cannot access screening outside facility")
                return self._json_response(200, self._format_screening_row(dict(row), include_advice=True))
            finally:
                conn.close()

        m_scr_img = re.fullmatch(r"/api/v1/screenings/([^/]+)/images/(original|roi|heatmap)", clean_path)
        if method == "GET" and m_scr_img:
            sid, kind = m_scr_img.group(1), m_scr_img.group(2)
            conn = get_connection(self.db_path)
            try:
                row = conn.execute(
                    """
                    SELECT s.original_key, s.roi_key, s.heatmap_key, p.facility_id
                    FROM screenings s JOIN patients p ON p.id = s.patient_id
                    WHERE s.id = ?
                    """,
                    (sid,),
                ).fetchone()
                if not row:
                    return self._error_response(404, "SCREENING_NOT_FOUND", "Screening not found")
                if user["role"] == "asha" and row["facility_id"] != user["facility_id"]:
                    return self._error_response(403, "FORBIDDEN", "Forbidden")
                key = row[f"{kind}_key"]
            finally:
                conn.close()

            if not key:
                return self._error_response(404, "IMAGE_NOT_FOUND", f"No {kind} image available")

            if str(key).startswith("demo_preset:"):
                preset = str(key).split(":", 1)[1]
                base_img = generate_synthetic_eye_image(preset)
                if kind == "original":
                    png_bytes = _pil_to_png_bytes(base_img)
                else:
                    img_rgb = np.array(base_img, dtype=np.uint8)
                    seg = segment_conjunctiva(img_rgb)
                    roi_pil, hm_pil = generate_cam_overlay(img_rgb, seg.mask)
                    png_bytes = _pil_to_png_bytes(roi_pil if kind == "roi" else hm_pil)
                return 200, {"Content-Type": "image/png", **self._cors_headers()}, png_bytes

            file_path = self.storage_dir / str(key)
            if not file_path.exists():
                return self._error_response(404, "IMAGE_FILE_MISSING", "Image file not found on storage")
            return (
                200,
                {"Content-Type": "image/png", **self._cors_headers()},
                file_path.read_bytes(),
            )

        m_scr_pdf = re.fullmatch(r"/api/v1/screenings/([^/]+)/report\.pdf", clean_path)
        if method == "GET" and m_scr_pdf:
            sid = m_scr_pdf.group(1)
            conn = get_connection(self.db_path)
            try:
                row = conn.execute(
                    """
                    SELECT s.*, p.patient_code, p.display_name AS patient_name, p.age_years, p.sex, p.is_pregnant, p.trimester, p.village, p.facility_id,
                           f.name AS facility_name, mv.version AS model_version
                    FROM screenings s
                    JOIN patients p ON p.id = s.patient_id
                    JOIN facilities f ON f.id = p.facility_id
                    JOIN model_versions mv ON mv.id = s.model_version_id
                    WHERE s.id = ?
                    """,
                    (sid,),
                ).fetchone()
                if not row:
                    return self._error_response(404, "SCREENING_NOT_FOUND", "Screening not found")
                if user["role"] == "asha" and row["facility_id"] != user["facility_id"]:
                    return self._error_response(403, "FORBIDDEN", "Forbidden")
                row_d = dict(row)
            finally:
                conn.close()

            formatted = self._format_screening_row(row_d, include_advice=True)
            patient_dict = {
                "patient_code": row_d["patient_code"],
                "display_name": row_d["patient_name"],
                "age_years": row_d["age_years"],
                "sex": row_d["sex"],
                "is_pregnant": bool(row_d["is_pregnant"]),
                "trimester": row_d["trimester"],
                "village": row_d["village"],
                "facility_id": row_d["facility_name"],
            }
            sev_key = row_d["severity"] if row_d["severity"] in self.diet_advice else "mild"
            pdf_images: dict[str, bytes] = {}
            for kind in ("roi", "heatmap"):
                key_val = row_d.get(f"{kind}_key")
                if not key_val:
                    continue
                if str(key_val).startswith("demo_preset:"):
                    preset = str(key_val).split(":", 1)[1]
                    base_img = _load_sample_preset_image(preset).convert("RGB")
                    img_rgb = np.array(base_img, dtype=np.uint8)
                    seg = segment_conjunctiva(img_rgb)
                    roi_pil, hm_pil = generate_cam_overlay(img_rgb, seg.mask)
                    pdf_images[kind] = _pil_to_png_bytes(roi_pil if kind == "roi" else hm_pil)
                else:
                    fpath = self.storage_dir / str(key_val)
                    if fpath.exists():
                        pdf_images[kind] = fpath.read_bytes()

            pdf_bytes = generate_screening_pdf(formatted, patient_dict, self.diet_advice[sev_key], images=pdf_images)
            return (
                200,
                {
                    "Content-Type": "application/pdf",
                    "Content-Disposition": f'inline; filename="OcuSense_{sid}.pdf"',
                    **self._cors_headers(),
                },
                pdf_bytes,
            )

        m_scr_rev = re.fullmatch(r"/api/v1/screenings/([^/]+)/reviews", clean_path)
        if method == "POST" and m_scr_rev:
            if user["role"] not in {"supervisor", "admin"}:
                return self._error_response(403, "FORBIDDEN", "Only supervisors or admins can submit clinical reviews")
            sid = m_scr_rev.group(1)
            try:
                data = self._parse_json_body(body_bytes)
            except (ValueError, json.JSONDecodeError) as exc:
                return self._error_response(400, "INVALID_JSON", str(exc))

            decision = str(data.get("decision") or "").strip().lower()
            if decision not in {"agree", "disagree", "refer"}:
                return self._error_response(400, "VALIDATION_ERROR", "decision must be agree, disagree, or refer")

            lab_hb = float(data["lab_hb"]) if data.get("lab_hb") is not None and data.get("lab_hb") != "" else None
            if lab_hb is not None and (lab_hb < 2.0 or lab_hb > 22.0):
                return self._error_response(400, "VALIDATION_ERROR", "lab_hb must be between 2.0 and 22.0 g/dL")
            remark = str(data.get("remark") or "").strip()

            conn = get_connection(self.db_path)
            try:
                scr = conn.execute("SELECT id FROM screenings WHERE id = ?", (sid,)).fetchone()
                if not scr:
                    return self._error_response(404, "SCREENING_NOT_FOUND", "Screening not found")
                rev_id = f"rev-{uuid.uuid4().hex[:10]}"
                now_iso = _utc_now_iso()
                conn.execute(
                    """
                    INSERT INTO reviews (id, screening_id, reviewer_id, lab_hb, decision, remark, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (rev_id, sid, user["id"], lab_hb, decision, remark, now_iso),
                )
                conn.commit()
            finally:
                conn.close()

            self._write_audit(user["id"], "CREATE", "review", rev_id, client_ip)
            return self._json_response(
                201,
                {
                    "id": rev_id,
                    "screening_id": sid,
                    "reviewer_id": user["id"],
                    "lab_hb": lab_hb,
                    "decision": decision,
                    "remark": remark,
                    "created_at": now_iso,
                },
            )

        # Analytics endpoints (supervisor+)
        if method == "GET" and clean_path.startswith("/api/v1/analytics/"):
            if user["role"] not in {"supervisor", "admin"}:
                return self._error_response(403, "FORBIDDEN", "Supervisor or Admin role required")

            conn = get_connection(self.db_path)
            try:
                if clean_path == "/api/v1/analytics/summary":
                    rows = conn.execute(
                        """
                        SELECT s.status, s.hb_pred, s.severity, f.id AS facility_id, f.name AS facility_name
                        FROM screenings s
                        JOIN patients p ON p.id = s.patient_id
                        JOIN facilities f ON f.id = p.facility_id
                        """
                    ).fetchall()
                    total = len(rows)
                    completed = [r for r in rows if r["status"] in {"completed", "low_confidence"}]
                    rejected = sum(1 for r in rows if r["status"] == "rejected_quality")
                    sev_counts = {"normal": 0, "mild": 0, "moderate": 0, "severe": 0}
                    fac_map: dict[str, dict] = {}
                    hbs: list[float] = []
                    for r in completed:
                        sev = r["severity"]
                        if sev in sev_counts:
                            sev_counts[sev] += 1
                        if r["hb_pred"] is not None:
                            hbs.append(float(r["hb_pred"]))
                        fid = r["facility_id"]
                        if fid not in fac_map:
                            fac_map[fid] = {"facility_id": fid, "facility_name": r["facility_name"], "total": 0, "anemic": 0}
                        fac_map[fid]["total"] += 1
                        if sev in {"mild", "moderate", "severe"}:
                            fac_map[fid]["anemic"] += 1

                    anemic = sev_counts["mild"] + sev_counts["moderate"] + sev_counts["severe"]
                    n_comp = len(completed)
                    return self._json_response(
                        200,
                        {
                            "total_screenings": total,
                            "completed_screenings": n_comp,
                            "rejected_quality_count": rejected,
                            "rejection_rate": round(rejected / total, 3) if total else 0.0,
                            "anemic_count": anemic,
                            "anemic_rate": round(anemic / n_comp, 3) if n_comp else 0.0,
                            "severe_count": sev_counts["severe"],
                            "mean_hb": round(sum(hbs) / len(hbs), 2) if hbs else None,
                            "severity_breakdown": sev_counts,
                            "facility_breakdown": list(fac_map.values()),
                        },
                    )

                if clean_path == "/api/v1/analytics/geo":
                    fac_rows = conn.execute("SELECT * FROM facilities ORDER BY name").fetchall()
                    scr_rows = conn.execute(
                        """
                        SELECT s.hb_pred, s.severity, s.status, p.facility_id
                        FROM screenings s JOIN patients p ON p.id = s.patient_id
                        WHERE s.status IN ('completed', 'low_confidence')
                        """
                    ).fetchall()
                    by_fac: dict[str, list] = {f["id"]: [] for f in fac_rows}
                    for s in scr_rows:
                        by_fac.setdefault(s["facility_id"], []).append(s)

                    points = []
                    for f in fac_rows:
                        items = by_fac.get(f["id"], [])
                        tot = len(items)
                        anemic = sum(1 for i in items if i["severity"] in {"mild", "moderate", "severe"})
                        severe = sum(1 for i in items if i["severity"] == "severe")
                        hbs = [float(i["hb_pred"]) for i in items if i["hb_pred"] is not None]
                        rate = round(anemic / tot, 3) if tot else 0.0
                        risk = "high" if (severe > 0 or rate >= 0.65) else ("moderate" if rate >= 0.35 else "low")
                        points.append(
                            {
                                "facility_id": f["id"],
                                "name": f["name"],
                                "block": f["block"],
                                "lat": f["lat"],
                                "lon": f["lon"],
                                "total": tot,
                                "anemic_count": anemic,
                                "severe_count": severe,
                                "anemic_rate": rate,
                                "mean_hb": round(sum(hbs) / len(hbs), 2) if hbs else None,
                                "risk_level": risk,
                            }
                        )
                    return self._json_response(200, {"items": points, "district": "Indore, Madhya Pradesh"})

                if clean_path == "/api/v1/analytics/model-agreement":
                    paired_rows = conn.execute(
                        """
                        SELECT r.screening_id, r.lab_hb, r.decision, r.remark, r.created_at,
                               s.hb_pred, s.severity, p.patient_code
                        FROM reviews r
                        JOIN screenings s ON s.id = r.screening_id
                        JOIN patients p ON p.id = s.patient_id
                        WHERE r.lab_hb IS NOT NULL AND s.hb_pred IS NOT NULL
                        ORDER BY r.created_at DESC
                        """
                    ).fetchall()
                    paired = []
                    abs_errs = []
                    sq_errs = []
                    biases = []
                    for pr in paired_rows:
                        err = float(pr["hb_pred"]) - float(pr["lab_hb"])
                        abs_errs.append(abs(err))
                        sq_errs.append(err * err)
                        biases.append(err)
                        paired.append(
                            {
                                "screening_id": pr["screening_id"],
                                "patient_code": pr["patient_code"],
                                "pred_hb": round(float(pr["hb_pred"]), 1),
                                "lab_hb": round(float(pr["lab_hb"]), 1),
                                "error": round(err, 2),
                                "decision": pr["decision"],
                                "severity": pr["severity"],
                            }
                        )
                    n = len(paired)
                    return self._json_response(
                        200,
                        {
                            "paired_count": n,
                            "mae": round(sum(abs_errs) / n, 2) if n else None,
                            "rmse": round(math.sqrt(sum(sq_errs) / n), 2) if n else None,
                            "mean_bias": round(sum(biases) / n, 2) if n else None,
                            "items": paired,
                        },
                    )

                if clean_path == "/api/v1/analytics/export.csv":
                    import csv as _csv

                    export_rows = conn.execute(
                        """
                        SELECT s.id AS screening_id, s.captured_at, s.status, s.hb_pred, s.hb_low, s.hb_high,
                               s.anemia_prob, s.severity, s.threshold_used, s.borderline, s.roi_source, s.latency_ms,
                               p.patient_code, p.age_years, p.sex, p.is_pregnant, p.village,
                               f.name AS facility_name, f.block AS block, mv.version AS model_version
                        FROM screenings s
                        JOIN patients p ON p.id = s.patient_id
                        JOIN facilities f ON f.id = p.facility_id
                        JOIN model_versions mv ON mv.id = s.model_version_id
                        ORDER BY s.captured_at DESC
                        """
                    ).fetchall()
                    csv_buf = io.StringIO()
                    cols = [
                        "screening_id", "patient_code", "captured_at", "facility_name", "block", "village",
                        "age_years", "sex", "is_pregnant", "status", "hb_pred", "hb_low", "hb_high",
                        "anemia_prob", "severity", "threshold_used", "borderline", "roi_source",
                        "model_version", "latency_ms",
                    ]
                    writer = _csv.DictWriter(csv_buf, fieldnames=cols)
                    writer.writeheader()
                    for r in export_rows:
                        writer.writerow(dict(r))
                    return (
                        200,
                        {
                            "Content-Type": "text/csv; charset=utf-8",
                            "Content-Disposition": 'attachment; filename="ocusense_deidentified_export.csv"',
                            **self._cors_headers(),
                        },
                        csv_buf.getvalue().encode("utf-8"),
                    )
            finally:
                conn.close()

        return self._error_response(404, "NOT_FOUND", f"Route {method} {clean_path} not found")
