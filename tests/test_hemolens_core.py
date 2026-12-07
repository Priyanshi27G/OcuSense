"""Unit tests for hemolens_core (WHO thresholds, quality gate, and inference pipeline)."""

from __future__ import annotations

import unittest

import numpy as np

from hemolens_core import (
    assess_image_quality,
    classify_who_severity,
    generate_synthetic_eye_image,
    normalize_shades_of_gray,
    rgb_to_lab,
    run_inference_pipeline,
    segment_conjunctiva,
)


class TestWhoSeverityClassification(unittest.TestCase):
    """Table-driven verification of WHO 2024 haemoglobin cutoffs and borderline rules."""

    def test_who_groups_and_boundaries(self) -> None:
        cases = [
            # (hb, age, sex, is_pregnant, trimester, expected_level, expected_threshold)
            (10.5, 1.5, "F", False, None, "normal", 10.5),
            (10.0, 1.5, "M", False, None, "mild", 10.5),
            (8.5, 1.5, "F", False, None, "moderate", 10.5),
            (6.8, 1.5, "F", False, None, "severe", 10.5),
            (11.0, 3.0, "M", False, None, "normal", 11.0),
            (10.4, 3.0, "F", False, None, "mild", 11.0),
            (11.5, 8.0, "M", False, None, "normal", 11.5),
            (11.2, 13.0, "F", False, None, "mild", 12.0),
            (12.0, 26.0, "F", False, None, "normal", 12.0),
            (11.4, 26.0, "F", False, None, "mild", 12.0),
            (9.5, 26.0, "F", False, None, "moderate", 12.0),
            (7.5, 26.0, "F", False, None, "severe", 12.0),
            (11.0, 25.0, "F", True, 1, "normal", 11.0),
            (10.5, 25.0, "F", True, 2, "normal", 10.5),
            (10.2, 25.0, "F", True, 3, "mild", 11.0),
            (13.0, 30.0, "M", False, None, "normal", 13.0),
            (12.2, 30.0, "M", False, None, "mild", 13.0),
        ]
        for hb, age, sex, preg, tri, exp_lvl, exp_thr in cases:
            with self.subTest(hb=hb, age=age, sex=sex, preg=preg, tri=tri):
                res = classify_who_severity(hb, age, sex, is_pregnant=preg, trimester=tri)
                self.assertEqual(res.level, exp_lvl)
                self.assertAlmostEqual(res.threshold_used, exp_thr)

    def test_borderline_detection(self) -> None:
        # Interval straddles threshold (12.0) even though point estimate is 11.4
        res = classify_who_severity(
            hb=11.4,
            age_years=26.0,
            sex="F",
            is_pregnant=False,
            hb_interval=(10.3, 12.5),
        )
        self.assertTrue(res.borderline)

        # Interval completely below threshold (12.0) and point far from 12.0
        res_non_border = classify_who_severity(
            hb=9.0,
            age_years=26.0,
            sex="F",
            is_pregnant=False,
            hb_interval=(8.0, 10.0),
        )
        self.assertFalse(res_non_border.borderline)


class TestQualityGateAndSegmentation(unittest.TestCase):
    """Verify quality gate acceptance/rejection and ROI segmentation."""

    def test_color_utilities_preserve_shape(self) -> None:
        img = np.array(generate_synthetic_eye_image("healthy"), dtype=np.uint8)
        lab = rgb_to_lab(img)
        self.assertEqual(lab.shape, img.shape)
        norm = normalize_shades_of_gray(img, p=6)
        self.assertEqual(norm.shape, img.shape)
        self.assertEqual(norm.dtype, np.uint8)

    def test_sharp_healthy_passes_and_blurry_fails(self) -> None:
        healthy_rgb = np.array(generate_synthetic_eye_image("healthy"), dtype=np.uint8)
        seg = segment_conjunctiva(healthy_rgb)
        self.assertGreater(seg.coverage, 0.015)
        q_ok = assess_image_quality(healthy_rgb, seg.mask)
        self.assertTrue(q_ok.passed, f"Expected healthy image to pass quality gate, got {q_ok.reasons}")

        blurry_rgb = np.array(generate_synthetic_eye_image("blurry_bad"), dtype=np.uint8)
        q_bad = assess_image_quality(blurry_rgb)
        self.assertFalse(q_bad.passed)
        self.assertTrue(any("blurry" in r.lower() for r in q_bad.reasons))
        self.assertTrue(any("dark" in r.lower() for r in q_bad.reasons))


class TestInferencePipeline(unittest.TestCase):
    """Verify end-to-end Hb prediction monotonicity, conformal intervals, and CAM output."""

    def test_monotonic_presets_and_outputs(self) -> None:
        results = {}
        for preset in ("healthy", "mild_anemia", "severe_anemia"):
            img = generate_synthetic_eye_image(preset)
            res, imgs = run_inference_pipeline(img, age_years=26.0, sex="F", is_pregnant=False)
            self.assertEqual(res["status"], "completed", f"{preset} failed: {res}")
            self.assertIn("original", imgs)
            self.assertIn("roi", imgs)
            self.assertIn("heatmap", imgs)
            self.assertGreater(imgs["roi"].width, 20)
            self.assertEqual(imgs["heatmap"].size, imgs["original"].size)

            ci = res["hb_interval"]
            self.assertLess(ci["low"], res["hb_estimate"])
            self.assertGreater(ci["high"], res["hb_estimate"])
            self.assertAlmostEqual(ci["confidence"], 0.90)
            results[preset] = res

        self.assertGreater(results["healthy"]["hb_estimate"], results["mild_anemia"]["hb_estimate"])
        self.assertGreater(results["mild_anemia"]["hb_estimate"], results["severe_anemia"]["hb_estimate"])
        self.assertEqual(results["healthy"]["severity"]["level"], "normal")
        self.assertEqual(results["mild_anemia"]["severity"]["level"], "mild")
        self.assertIn(results["severe_anemia"]["severity"]["level"], ("moderate", "severe"))

    def test_blurry_image_rejected_without_prediction(self) -> None:
        blurry = generate_synthetic_eye_image("blurry_bad")
        res, imgs = run_inference_pipeline(blurry, age_years=26.0, sex="F")
        self.assertEqual(res["status"], "rejected_quality")
        self.assertEqual(imgs, {})


if __name__ == "__main__":
    unittest.main()
