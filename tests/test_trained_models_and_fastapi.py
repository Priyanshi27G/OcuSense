"""Integration tests for trained OcuSense models, FastAPI /docs + multipart uploads, and Alembic."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfReader

from app.fastapi_app import app as fastapi_app
from hemolens_core.predictor import load_model_bundle, run_inference_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "backend" / "app" / "assets" / "samples"


class TestTrainedModelsAndFastAPI(unittest.TestCase):
    """Verify trained OcuSense artifacts, FastAPI routes, multipart uploads, and Alembic migrations."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "test_fastapi.db")
        self.storage_dir = str(Path(self.tmpdir.name) / "storage")
        os.environ["HEMOLENS_DB_PATH"] = self.db_path
        os.environ["STORAGE_LOCAL_DIR"] = self.storage_dir
        self.client = TestClient(fastapi_app)

    def tearDown(self) -> None:
        os.environ.pop("HEMOLENS_DB_PATH", None)
        os.environ.pop("STORAGE_LOCAL_DIR", None)
        self.tmpdir.cleanup()

    def test_trained_ocusense_bundle_on_clinical_samples(self) -> None:
        bundle = load_model_bundle(force_reload=True)
        self.assertIsNotNone(bundle, "Expected trained ocusense-v1.0.0 bundle to be present")
        assert bundle is not None
        self.assertIsNotNone(bundle.unet)
        self.assertIsNotNone(bundle.tabular_pipeline)
        self.assertIsNotNone(bundle.cnn)
        self.assertGreater(bundle.conformal_q90, 0.2)

        with Image.open(SAMPLES_DIR / "clinical_anemic.png") as im_a:
            res_a, imgs_a = run_inference_pipeline(im_a, age_years=3.0, sex="F")
        with Image.open(SAMPLES_DIR / "clinical_normal.png") as im_n:
            res_n, imgs_n = run_inference_pipeline(im_n, age_years=3.0, sex="F")
        with Image.open(SAMPLES_DIR / "clinical_fulleye.jpg") as im_eye:
            res_eye, imgs_eye = run_inference_pipeline(im_eye, age_years=22.0, sex="F")

        self.assertEqual(res_a["status"], "completed")
        self.assertEqual(res_n["status"], "completed")
        self.assertEqual(res_eye["status"], "completed")
        self.assertEqual(res_a["model_version"], "ocusense-v1.0.0")
        self.assertEqual(res_a["roi_source"], "alpha_foreground")
        self.assertEqual(res_eye["roi_source"], "unet_v1")
        self.assertGreater(res_n["hb_estimate"], res_a["hb_estimate"])
        self.assertEqual(imgs_a["heatmap"].size, imgs_a["original"].size)
        self.assertIn("roi", imgs_eye)
        self.assertAlmostEqual(res_a["hb_interval"]["confidence"], 0.90)

    def test_fastapi_docs_multipart_trends_csv_and_pdf(self) -> None:
        r_docs = self.client.get("/docs")
        self.assertEqual(r_docs.status_code, 200)
        self.assertIn("Swagger UI", r_docs.text)

        r_spec = self.client.get("/openapi.json")
        self.assertEqual(r_spec.status_code, 200)
        self.assertIn("/api/v1/screenings/upload", r_spec.json()["paths"])

        r_samples = self.client.get("/api/v1/samples")
        self.assertEqual(r_samples.status_code, 200)
        presets = [item["preset"] for item in r_samples.json()["items"]]
        self.assertIn("clinical_anemic", presets)
        self.assertIn("clinical_fulleye", presets)

        # Login as ASHA worker & Supervisor
        tok_asha = self.client.post(
            "/api/v1/auth/login",
            json={"email": "asha@hemolens.in", "password": "asha123"},
        ).json()["access_token"]
        tok_sup = self.client.post(
            "/api/v1/auth/login",
            json={"email": "doctor@hemolens.in", "password": "doctor123"},
        ).json()["access_token"]

        patients = self.client.get(
            "/api/v1/patients",
            headers={"Authorization": f"Bearer {tok_asha}"},
        ).json()["items"]
        pid = patients[0]["id"]

        # Multipart upload with real held-out full-eye clinical image
        img_bytes = (SAMPLES_DIR / "clinical_fulleye.jpg").read_bytes()
        r_up = self.client.post(
            "/api/v1/screenings/upload",
            headers={"Authorization": f"Bearer {tok_asha}"},
            data={"patient_id": pid, "lat": "22.975", "lon": "75.828"},
            files={"image": ("clinical_fulleye.jpg", img_bytes, "image/jpeg")},
        )
        self.assertEqual(r_up.status_code, 201, r_up.text)
        scr = r_up.json()
        self.assertEqual(scr["roi_source"], "unet_v1")
        self.assertEqual(scr["model_version"], "ocusense-v1.0.0")

        # Patient longitudinal trends endpoint
        r_trends = self.client.get(
            f"/api/v1/patients/{pid}/trends",
            headers={"Authorization": f"Bearer {tok_asha}"},
        )
        self.assertEqual(r_trends.status_code, 200)
        self.assertGreaterEqual(len(r_trends.json()["points"]), 2)

        # ReportLab PDF with embedded ROI/CAM images
        r_pdf = self.client.get(
            f"/api/v1/screenings/{scr['screening_id']}/report.pdf",
            headers={"Authorization": f"Bearer {tok_asha}"},
        )
        self.assertEqual(r_pdf.status_code, 200)
        self.assertTrue(r_pdf.content.startswith(b"%PDF-1.4"))
        pdf_txt = PdfReader(io.BytesIO(r_pdf.content)).pages[0].extract_text()
        self.assertIn("OCUSENSE", pdf_txt)
        self.assertIn(f"{scr['hb_estimate']:.1f} g/dL", pdf_txt)

        # Supervisor de-identified CSV export
        r_csv = self.client.get(
            "/api/v1/analytics/export.csv",
            headers={"Authorization": f"Bearer {tok_sup}"},
        )
        self.assertEqual(r_csv.status_code, 200)
        self.assertIn("screening_id,patient_code", r_csv.text)
        self.assertIn(scr["screening_id"], r_csv.text)

    def test_alembic_initial_migration_on_fresh_db(self) -> None:
        alembic_bin = REPO_ROOT / ".venv" / "bin" / "alembic"
        fresh_db = Path(self.tmpdir.name) / "alembic_migrated.db"
        env = dict(os.environ)
        env["HEMOLENS_DB_PATH"] = str(fresh_db)
        proc = subprocess.run(
            [str(alembic_bin), "upgrade", "head"],
            cwd=str(REPO_ROOT / "backend"),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(fresh_db.exists())


if __name__ == "__main__":
    unittest.main()
