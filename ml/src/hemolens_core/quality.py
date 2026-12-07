"""Image quality gate checks for blur, exposure, glare, resolution, and ROI visibility."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class QualityCheckResult:
    """Structured outcome from the OcuSense image quality gate."""

    passed: bool
    blur_score: float
    brightness_score: float
    glare_ratio: float
    roi_coverage: float
    resolution_ok: bool
    reasons: list[str]
    warnings: list[str]

    def to_dict(self) -> dict:
        """Convert result into a JSON-serializable dictionary."""
        return asdict(self)


def compute_laplacian_variance(gray: np.ndarray) -> float:
    """Compute 2D discrete Laplacian variance as a sharpness/focus metric."""
    if gray.ndim != 2 or gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    g = gray.astype(np.float64)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.var(lap))


def assess_image_quality(
    image_rgb: np.ndarray, roi_mask: np.ndarray | None = None
) -> QualityCheckResult:
    """Evaluate resolution, brightness, blur, glare, and ROI visibility."""
    h, w = image_rgb.shape[:2]
    reasons: list[str] = []
    warnings: list[str] = []

    min_dim = min(h, w)
    max_dim = max(h, w)
    resolution_ok = min_dim >= 40 and max_dim >= 150
    if not resolution_ok:
        reasons.append("Image resolution is too small — move closer to the eye")
    elif min_dim < 480:
        warnings.append("Resolution below 480px; cropped conjunctiva or low-res input")

    img_f = image_rgb.astype(np.float64)
    luminance = 0.299 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.114 * img_f[..., 2]

    if roi_mask is not None and np.any(roi_mask > 0):
        fg_lum = luminance[roi_mask > 0]
        brightness_score = float(np.mean(fg_lum))
        region = img_f[roi_mask > 0]
        roi_coverage = float(np.mean(roi_mask > 0))
    else:
        brightness_score = float(np.mean(luminance))
        y0, y1 = int(0.25 * h), int(0.75 * h)
        x0, x1 = int(0.25 * w), int(0.75 * w)
        region = img_f[y0:y1, x0:x1].reshape(-1, 3)
        roi_coverage = 0.08

    if brightness_score < 40.0:
        reasons.append("Image is too dark — use natural daylight or bright white light")
    elif brightness_score > 232.0:
        reasons.append("Image is overexposed — avoid direct flash")

    blur_score = compute_laplacian_variance(luminance)
    if blur_score < 18.0:
        reasons.append("Image is blurry — hold phone steady 10–15 cm from the lower eyelid")

    max_rgb = np.max(region, axis=-1)
    min_rgb = np.min(region, axis=-1)
    glare_pixels = (max_rgb > 245.0) & ((max_rgb - min_rgb) < 22.0)
    glare_ratio = float(np.mean(glare_pixels)) if region.size > 0 else 0.0
    if glare_ratio > 0.14:
        reasons.append("Excessive glare detected — turn off flash")

    if roi_coverage < 0.015:
        reasons.append(
            "Lower palpebral conjunctiva ROI not clearly visible — gently pull lower eyelid down"
        )

    return QualityCheckResult(
        passed=len(reasons) == 0,
        blur_score=round(blur_score, 2),
        brightness_score=round(brightness_score, 2),
        glare_ratio=round(glare_ratio, 4),
        roi_coverage=round(roi_coverage, 4),
        resolution_ok=resolution_ok,
        reasons=reasons,
        warnings=warnings,
    )
