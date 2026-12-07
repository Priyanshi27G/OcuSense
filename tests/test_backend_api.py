"""Integration tests for the HemoLens HTTP API, RBAC, screenings, PDF reports, and analytics."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from pypdf import PdfReader

from app.main import HemoLensApplication


class TestHemoLensBackendAPI(unittest.TestCase):
    """End-to-end API tests backed by an isolated temporary SQLite database and storage folder."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "test_hemolens.db")
        self.storage_dir = str(Path(self.tmpdir.name) / "storage")
        os.environ["HEMOLENS_DB_PATH"] = self.db_path
        self.app = HemoLensApplication(db_path=self.db_path, storage_dir=self.storage_dir)

    def tearDown(self) -> None:
        os.environ.pop("HEMOLENS_DB_PATH", None)
        self.tmpdir.cleanup()

    def _request(
        self,
        method: str,
        path: str,
        token: str | None = None,
        json_body: dict | None = None,
        query: dict[str, list[str]] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        body = b""
        if json_body is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(json_body).encode("utf-8")
        return self.app.handle_request(method, path, query_params=query, headers=headers, body_bytes=body)

    def _login(self, email: str, password: str) -> str:
        status, _, body = self._request("POST", "/api/v1/auth/login", json_body={"email": email, "password": password})
        self.assertEqual(status, 200)
        return json.loads(body.decode("utf-8"))["access_token"]

    def test_health_ready_and_frontend_served(self) -> None:
        st_h, _, b_h = self._request("GET", "/api/v1/health")
        self.assertEqual(st_h, 200)
        self.assertEqual(json.loads(b_h)["status"], "ok")

        st_r, _, b_r = self._request("GET", "/api/v1/ready")
        self.assertEqual(st_r, 200)
        self.assertTrue(json.loads(b_r)["ready"])

        st_ui, hdr_ui, b_ui = self._request("GET", "/")
        self.assertEqual(st_ui, 200)
        self.assertIn("text/html", hdr_ui["Content-Type"])
        self.assertIn(b"HemoLens", b_ui)

    def test_full_screening_pdf_review_and_analytics_flow(self) -> None:
        # Invalid password rejected
        st_bad, _, _ = self._request(
            "POST", "/api/v1/auth/login", json_body={"email": "asha@hemolens.in", "password": "wrong"}
        )
        self.assertEqual(st_bad, 401)

        asha_token = self._login("asha@hemolens.in", "asha123")
        sup_token = self._login("doctor@hemolens.in", "doctor123")

        # Patient creation requires consent
        st_no_consent, _, _ = self._request(
            "POST",
            "/api/v1/patients",
            token=asha_token,
            json_body={"age_years": 24, "sex": "F", "village": "Sanwer", "consent": False},
        )
        self.assertEqual(st_no_consent, 400)

        # Create patient
        st_pat, _, b_pat = self._request(
            "POST",
            "/api/v1/patients",
            token=asha_token,
            json_body={
                "display_name": "Test Patient",
                "age_years": 26,
                "sex": "F",
                "is_pregnant": False,
                "village": "Kshipra",
                "consent": True,
            },
        )
        self.assertEqual(st_pat, 201)
        patient = json.loads(b_pat)

        # List patients
        st_list, _, b_list = self._request("GET", "/api/v1/patients", token=asha_token)
        self.assertEqual(st_list, 200)
        self.assertTrue(any(p["id"] == patient["id"] for p in json.loads(b_list)["items"]))

        # Blurry image rejected by quality gate (422)
        st_rej, _, b_rej = self._request(
            "POST",
            "/api/v1/screenings",
            token=asha_token,
            json_body={"patient_id": patient["id"], "sample_preset": "blurry_bad"},
        )
        self.assertEqual(st_rej, 422)
        self.assertEqual(json.loads(b_rej)["status"], "rejected_quality")

        # Valid mild anaemia screening (201)
        st_ok, _, b_ok = self._request(
            "POST",
            "/api/v1/screenings",
            token=asha_token,
            json_body={"patient_id": patient["id"], "sample_preset": "mild_anemia", "lat": 22.975, "lon": 75.828},
        )
        self.assertEqual(st_ok, 201)
        scr = json.loads(b_ok)
        self.assertEqual(scr["status"], "completed")
        self.assertEqual(scr["severity"]["level"], "mild")
        self.assertIsNotNone(scr["hb_estimate"])

        # Fetch ROI & heatmap PNGs
        for kind in ("original", "roi", "heatmap"):
            st_img, hdr_img, b_img = self._request(
                "GET", f"/api/v1/screenings/{scr['screening_id']}/images/{kind}", token=asha_token
            )
            self.assertEqual(st_img, 200)
            self.assertEqual(hdr_img["Content-Type"], "image/png")
            self.assertTrue(b_img.startswith(b"\x89PNG"))

        # Fetch PDF report
        st_pdf, hdr_pdf, b_pdf = self._request(
            "GET", f"/api/v1/screenings/{scr['screening_id']}/report.pdf", token=asha_token
        )
        self.assertEqual(st_pdf, 200)
        self.assertEqual(hdr_pdf["Content-Type"], "application/pdf")
        self.assertTrue(b_pdf.startswith(b"%PDF-1.4"))
        self.assertIn(b"%%EOF", b_pdf)
        pdf_text = PdfReader(io.BytesIO(b_pdf)).pages[0].extract_text()
        self.assertIn(f"{scr['hb_estimate']:.1f} g/dL", pdf_text)
        expected_prob = f"{int(float(scr['anemia_probability']) * 100)}%"
        self.assertIn(f"Anaemia Probability: {expected_prob}", pdf_text)

        # RBAC: ASHA cannot submit supervisor reviews or query supervisor analytics
        st_forbid_rev, _, _ = self._request(
            "POST",
            f"/api/v1/screenings/{scr['screening_id']}/reviews",
            token=asha_token,
            json_body={"decision": "agree", "lab_hb": 11.2},
        )
        self.assertEqual(st_forbid_rev, 403)
        st_forbid_ana, _, _ = self._request("GET", "/api/v1/analytics/summary", token=asha_token)
        self.assertEqual(st_forbid_ana, 403)

        # Supervisor submits lab CBC review
        st_rev, _, b_rev = self._request(
            "POST",
            f"/api/v1/screenings/{scr['screening_id']}/reviews",
            token=sup_token,
            json_body={"decision": "agree", "lab_hb": 11.1, "remark": "Confirmed via lab CBC"},
        )
        self.assertEqual(st_rev, 201)
        self.assertAlmostEqual(json.loads(b_rev)["lab_hb"], 11.1)

        # Supervisor queries analytics summary, geo, and model agreement
        st_sum, _, b_sum = self._request("GET", "/api/v1/analytics/summary", token=sup_token)
        self.assertEqual(st_sum, 200)
        summary = json.loads(b_sum)
        self.assertGreaterEqual(summary["total_screenings"], 12)
        self.assertGreaterEqual(summary["rejected_quality_count"], 2)

        st_geo, _, b_geo = self._request("GET", "/api/v1/analytics/geo", token=sup_token)
        self.assertEqual(st_geo, 200)
        self.assertEqual(len(json.loads(b_geo)["items"]), 4)

        st_agr, _, b_agr = self._request("GET", "/api/v1/analytics/model-agreement", token=sup_token)
        self.assertEqual(st_agr, 200)
        agr = json.loads(b_agr)
        self.assertGreaterEqual(agr["paired_count"], 5)
        self.assertIsNotNone(agr["mae"])


if __name__ == "__main__":
    unittest.main()
