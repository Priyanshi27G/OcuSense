"""FastAPI production web server for OcuSense (HemoLens) with Swagger /docs and multipart uploads."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sys
from typing import Any

from fastapi import Body, FastAPI, File, Form, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.main import HemoLensApplication  # noqa: E402


class LoginRequest(BaseModel):
    email: str = Field(..., examples=["asha@hemolens.in"])
    password: str = Field(..., examples=["asha123"])


class PatientCreateRequest(BaseModel):
    patient_code: str | None = None
    display_name: str | None = None
    age_years: float = Field(..., ge=0.5, le=120.0)
    sex: str = Field(..., pattern="^(F|M|O)$")
    is_pregnant: bool = False
    trimester: int | None = Field(default=None, ge=1, le=3)
    village: str
    facility_id: str | None = None
    consent: bool = True


class ScreeningJsonRequest(BaseModel):
    patient_id: str
    sample_preset: str | None = None
    image_base64: str | None = None
    manual_bbox: list[int] | None = None
    lat: float | None = None
    lon: float | None = None
    captured_at: str | None = None


class ReviewCreateRequest(BaseModel):
    decision: str = Field(..., pattern="^(agree|disagree|refer)$")
    lab_hb: float | None = Field(default=None, ge=2.0, le=22.0)
    remark: str | None = ""


def _build_core() -> HemoLensApplication:
    return HemoLensApplication(
        db_path=os.environ.get("HEMOLENS_DB_PATH"),
        storage_dir=os.environ.get("STORAGE_LOCAL_DIR"),
    )


_CORE_SINGLETON: HemoLensApplication | None = None
_CORE_DB_KEY: str | None = None


def get_core_app() -> HemoLensApplication:
    """Return cached HemoLensApplication, reinitializing if HEMOLENS_DB_PATH changed in tests."""
    global _CORE_SINGLETON, _CORE_DB_KEY  # noqa: PLW0603
    cur_db = os.environ.get("HEMOLENS_DB_PATH")
    if _CORE_SINGLETON is None or _CORE_DB_KEY != cur_db:
        _CORE_SINGLETON = _build_core()
        _CORE_DB_KEY = cur_db
    return _CORE_SINGLETON


def _to_fastapi_response(status: int, headers: dict[str, str], body: bytes) -> Response:
    media_type = headers.get("Content-Type", "application/json")
    clean_headers = {
        k: v
        for k, v in headers.items()
        if k.lower() not in {"content-type", "content-length"}
    }
    return Response(content=body, status_code=status, headers=clean_headers, media_type=media_type)


def _fwd_headers(request: Request) -> dict[str, str]:
    return {k: v for k, v in request.headers.items()}


def _fwd_query(request: Request) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for k, v in request.query_params.multi_items():
        out.setdefault(k, []).append(v)
    return out


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "127.0.0.1"


app = FastAPI(
    title="OcuSense Clinical Screening API",
    description=(
        "Non-invasive palpebral conjunctiva anaemia & haemoglobin estimation backend "
        "(U-Net ROI + HistGradientBoosting + GAP-CNN hybrid ensemble with 90% conformal uncertainty)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health", tags=["System"])
async def health(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/health", client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/ready", tags=["System"])
async def ready(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/ready", client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/samples", tags=["Samples"])
async def list_samples(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/samples", client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/samples/{filename}", tags=["Samples"])
async def get_sample_image(filename: str, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", f"/api/v1/samples/{filename}", client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.post("/api/v1/auth/login", tags=["Auth"])
async def login(payload: LoginRequest, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "POST",
        "/api/v1/auth/login",
        headers=_fwd_headers(request),
        body_bytes=payload.model_dump_json().encode("utf-8"),
        client_ip=_client_ip(request),
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/auth/me", tags=["Auth"])
async def auth_me(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/auth/me", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/facilities", tags=["Facilities & Models"])
async def list_facilities(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/facilities", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/models", tags=["Facilities & Models"])
async def list_models(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/models", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/models/active", tags=["Facilities & Models"])
async def active_model(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/models/active", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/patients", tags=["Patients"])
async def list_patients(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "GET", "/api/v1/patients", query_params=_fwd_query(request), headers=_fwd_headers(request), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.post("/api/v1/patients", tags=["Patients"])
async def create_patient(payload: PatientCreateRequest, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "POST",
        "/api/v1/patients",
        headers=_fwd_headers(request),
        body_bytes=payload.model_dump_json().encode("utf-8"),
        client_ip=_client_ip(request),
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/patients/{patient_id}", tags=["Patients"])
async def get_patient(patient_id: str, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "GET", f"/api/v1/patients/{patient_id}", headers=_fwd_headers(request), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/patients/{patient_id}/screenings", tags=["Patients"])
async def patient_screenings(patient_id: str, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "GET", f"/api/v1/patients/{patient_id}/screenings", headers=_fwd_headers(request), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/patients/{patient_id}/trends", tags=["Patients"])
async def patient_trends(patient_id: str, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "GET", f"/api/v1/patients/{patient_id}/trends", headers=_fwd_headers(request), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.post("/api/v1/quality/check", tags=["Screenings"])
async def quality_check(request: Request, payload: dict[str, Any] = Body(...)) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "POST",
        "/api/v1/quality/check",
        headers=_fwd_headers(request),
        body_bytes=json.dumps(payload).encode("utf-8"),
        client_ip=_client_ip(request),
    )
    return _to_fastapi_response(st, hdrs, body)


@app.post("/api/v1/screenings", tags=["Screenings"])
async def create_screening(request: Request) -> Response:
    """Create a screening via either JSON (base64 / sample_preset) or multipart/form-data upload."""
    ctype = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in ctype:
        form = await request.form()
        data: dict[str, Any] = {
            "patient_id": str(form.get("patient_id") or ""),
        }
        if form.get("sample_preset"):
            data["sample_preset"] = str(form.get("sample_preset"))
        if form.get("lat") not in (None, ""):
            data["lat"] = float(str(form.get("lat")))
        if form.get("lon") not in (None, ""):
            data["lon"] = float(str(form.get("lon")))
        if form.get("captured_at"):
            data["captured_at"] = str(form.get("captured_at"))
        if form.get("manual_bbox"):
            raw_bb = str(form.get("manual_bbox"))
            data["manual_bbox"] = json.loads(raw_bb)
        upload = form.get("image")
        if upload is not None and hasattr(upload, "read"):
            raw_bytes = await upload.read()
            data["image_base64"] = base64.b64encode(raw_bytes).decode("ascii")
        raw_body = json.dumps(data).encode("utf-8")
    else:
        raw_body = await request.body()

    hdrs_in = _fwd_headers(request)
    hdrs_in["content-type"] = "application/json"
    st, hdrs, body = get_core_app().handle_request(
        "POST", "/api/v1/screenings", headers=hdrs_in, body_bytes=raw_body, client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.post("/api/v1/screenings/upload", tags=["Screenings"])
async def upload_screening_multipart(
    request: Request,
    patient_id: str = Form(...),
    image: UploadFile = File(...),
    lat: float | None = Form(None),
    lon: float | None = Form(None),
    manual_bbox: str | None = Form(None),
) -> Response:
    """Typed OpenAPI multipart/form-data endpoint for direct mobile/browser file uploads."""
    raw_bytes = await image.read()
    data: dict[str, Any] = {
        "patient_id": patient_id,
        "image_base64": base64.b64encode(raw_bytes).decode("ascii"),
    }
    if lat is not None:
        data["lat"] = lat
    if lon is not None:
        data["lon"] = lon
    if manual_bbox:
        data["manual_bbox"] = json.loads(manual_bbox)
    hdrs_in = _fwd_headers(request)
    hdrs_in["content-type"] = "application/json"
    st, hdrs, body = get_core_app().handle_request(
        "POST", "/api/v1/screenings", headers=hdrs_in, body_bytes=json.dumps(data).encode("utf-8"), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/screenings", tags=["Screenings"])
async def list_screenings(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "GET", "/api/v1/screenings", query_params=_fwd_query(request), headers=_fwd_headers(request), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/screenings/{screening_id}", tags=["Screenings"])
async def get_screening(screening_id: str, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "GET", f"/api/v1/screenings/{screening_id}", headers=_fwd_headers(request), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/screenings/{screening_id}/images/{kind}", tags=["Screenings"])
async def get_screening_image(screening_id: str, kind: str, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "GET", f"/api/v1/screenings/{screening_id}/images/{kind}", headers=_fwd_headers(request), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/screenings/{screening_id}/report.pdf", tags=["Screenings"])
async def get_screening_pdf(screening_id: str, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "GET", f"/api/v1/screenings/{screening_id}/report.pdf", headers=_fwd_headers(request), client_ip=_client_ip(request)
    )
    return _to_fastapi_response(st, hdrs, body)


@app.post("/api/v1/screenings/{screening_id}/reviews", tags=["Clinical Reviews"])
async def create_review(screening_id: str, payload: ReviewCreateRequest, request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request(
        "POST",
        f"/api/v1/screenings/{screening_id}/reviews",
        headers=_fwd_headers(request),
        body_bytes=payload.model_dump_json().encode("utf-8"),
        client_ip=_client_ip(request),
    )
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/analytics/summary", tags=["Analytics"])
async def analytics_summary(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/analytics/summary", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/analytics/geo", tags=["Analytics"])
async def analytics_geo(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/analytics/geo", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/analytics/model-agreement", tags=["Analytics"])
async def analytics_agreement(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/analytics/model-agreement", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/api/v1/analytics/export.csv", tags=["Analytics"])
async def analytics_export_csv(request: Request) -> Response:
    st, hdrs, body = get_core_app().handle_request("GET", "/api/v1/analytics/export.csv", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)


@app.get("/{full_path:path}", include_in_schema=False)
async def spa_fallback(full_path: str, request: Request) -> Response:
    target = "/" if not full_path else f"/{full_path}"
    st, hdrs, body = get_core_app().handle_request("GET", target, headers=_fwd_headers(request), client_ip=_client_ip(request))
    if st == 404 and not target.startswith("/api/"):
        st, hdrs, body = get_core_app().handle_request("GET", "/", headers=_fwd_headers(request), client_ip=_client_ip(request))
    return _to_fastapi_response(st, hdrs, body)
