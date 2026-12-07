"""Hand-crafted colour, pallor, and microvascular texture feature extraction on the segmented ROI."""

from __future__ import annotations

import numpy as np

from hemolens_core.color import rgb_to_lab


def _rgb_to_hsv_np(roi_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute HSV (H in [0, 360), S in [0, 1], V in [0, 1]) on Nx3 RGB pixels."""
    rgb = roi_rgb.astype(np.float64) / 255.0
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    cmax = np.max(rgb, axis=1)
    cmin = np.min(rgb, axis=1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-6
    r_mask = nz & (cmax == r)
    g_mask = nz & (cmax == g)
    b_mask = nz & (cmax == b)
    h[r_mask] = (60.0 * (((g[r_mask] - b[r_mask]) / delta[r_mask]) % 6.0))
    h[g_mask] = (60.0 * (((b[g_mask] - r[g_mask]) / delta[g_mask]) + 2.0))
    h[b_mask] = (60.0 * (((r[b_mask] - g[b_mask]) / delta[b_mask]) + 4.0))

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    return h, s, cmax


def extract_features(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    age_years: float | None = None,
    sex: str | None = None,
) -> dict[str, float]:
    """Extract ~36 colour, pallor, and microvascular texture features inside the ROI mask."""
    if image_rgb.shape[:2] != mask.shape[:2]:
        raise ValueError("Image and mask spatial dimensions must match")

    mask_bool = mask.astype(bool)
    if not np.any(mask_bool):
        raise ValueError("ROI mask cannot be empty")

    h_img, _w_img = image_rgb.shape[:2]
    roi_rgb = image_rgb[mask_bool].astype(np.float64)
    r, g, b = roi_rgb[:, 0], roi_rgb[:, 1], roi_rgb[:, 2]

    r_mean, g_mean, b_mean = float(np.mean(r)), float(np.mean(g)), float(np.mean(b))
    rgb_sum = r_mean + g_mean + b_mean + 1e-6

    rg_ratio = float(r_mean / (g_mean + 1.0))
    rb_ratio = float(r_mean / (b_mean + 1.0))
    r_chromaticity = float(r_mean / rgb_sum)
    g_chromaticity = float(g_mean / rgb_sum)
    erythema_index = float(np.mean(np.log10((r + 1.0) / (g + 1.0))))
    erythema_std = float(np.std(np.log10((r + 1.0) / (g + 1.0))))

    # CIELAB statistics
    lab = rgb_to_lab(image_rgb)
    roi_lab = lab[mask_bool]
    l_vals, a_vals, b_vals = roi_lab[:, 0], roi_lab[:, 1], roi_lab[:, 2]
    lab_l_mean = float(np.mean(l_vals))
    lab_a_mean = float(np.mean(a_vals))
    lab_b_mean = float(np.mean(b_vals))

    # YCrCb chrominance (ITU-R BT.601)
    cr_vals = 128.0 + 0.500 * r - 0.418688 * g - 0.081312 * b
    cb_vals = 128.0 - 0.168736 * r - 0.331264 * g + 0.500 * b

    # HSV statistics + High Hue Ratio
    hue, sat, val = _rgb_to_hsv_np(roi_rgb)
    red_hue_mask = (hue <= 22.0) | (hue >= 338.0)
    high_hue_ratio = float(np.mean((r > g * 1.15) & (a_vals > 8.0)))
    hhr_hsv = float(np.mean(red_hue_mask & (sat > 0.18)))

    # Sclera / upper-band contrast
    y0, y1 = int(0.25 * h_img), int(0.45 * h_img)
    sclera_band_a = lab[y0:y1, :, 1]
    sclera_ref_a = float(np.median(sclera_band_a)) if sclera_band_a.size > 0 else 0.0
    sclera_contrast_a = lab_a_mean - sclera_ref_a

    # Shannon entropy of quantized a* channel
    hist_a, _ = np.histogram(np.clip(a_vals, -40.0, 80.0), bins=24, range=(-40.0, 80.0))
    probs_a = hist_a / max(1, hist_a.sum())
    probs_nz = probs_a[probs_a > 0]
    color_entropy_a = float(-np.sum(probs_nz * np.log2(probs_nz))) if probs_nz.size > 0 else 0.0

    # Microvascular & texture descriptors on Green and a* channels
    green_img = image_rgb[..., 1].astype(np.float64)
    gy, gx = np.gradient(green_img)
    grad_mag = np.hypot(gx, gy)
    roi_grad = grad_mag[mask_bool]
    vessel_gradient_mean = float(np.mean(roi_grad))
    vessel_gradient_p90 = float(np.percentile(roi_grad, 90))

    if green_img.shape[0] >= 3 and green_img.shape[1] >= 3:
        lap = (
            -4.0 * green_img[1:-1, 1:-1]
            + green_img[:-2, 1:-1]
            + green_img[2:, 1:-1]
            + green_img[1:-1, :-2]
            + green_img[1:-1, 2:]
        )
        inner_mask = mask_bool[1:-1, 1:-1]
        laplacian_energy_g = float(np.mean(np.abs(lap[inner_mask]))) if np.any(inner_mask) else 0.0
    else:
        laplacian_energy_g = 0.0

    feats = {
        "rgb_r_mean": round(r_mean, 4),
        "rgb_g_mean": round(g_mean, 4),
        "rgb_b_mean": round(b_mean, 4),
        "rgb_r_std": round(float(np.std(r)), 4),
        "rgb_g_std": round(float(np.std(g)), 4),
        "rgb_b_std": round(float(np.std(b)), 4),
        "rg_ratio": round(rg_ratio, 4),
        "rb_ratio": round(rb_ratio, 4),
        "r_chromaticity": round(r_chromaticity, 4),
        "g_chromaticity": round(g_chromaticity, 4),
        "erythema_index": round(erythema_index, 4),
        "erythema_std": round(erythema_std, 4),
        "lab_l_mean": round(lab_l_mean, 4),
        "lab_l_std": round(float(np.std(l_vals)), 4),
        "lab_a_mean": round(lab_a_mean, 4),
        "lab_a_median": round(float(np.median(a_vals)), 4),
        "lab_a_std": round(float(np.std(a_vals)), 4),
        "lab_a_p10": round(float(np.percentile(a_vals, 10)), 4),
        "lab_a_p25": round(float(np.percentile(a_vals, 25)), 4),
        "lab_a_p75": round(float(np.percentile(a_vals, 75)), 4),
        "lab_a_p90": round(float(np.percentile(a_vals, 90)), 4),
        "lab_b_mean": round(lab_b_mean, 4),
        "lab_b_std": round(float(np.std(b_vals)), 4),
        "a_over_l": round(float(lab_a_mean / (lab_l_mean + 1.0)), 4),
        "ycrcb_cr_mean": round(float(np.mean(cr_vals)), 4),
        "ycrcb_cr_std": round(float(np.std(cr_vals)), 4),
        "ycrcb_cb_mean": round(float(np.mean(cb_vals)), 4),
        "hsv_s_mean": round(float(np.mean(sat)), 4),
        "hsv_s_std": round(float(np.std(sat)), 4),
        "hsv_v_mean": round(float(np.mean(val)), 4),
        "hhr_hsv": round(hhr_hsv, 4),
        "high_hue_ratio": round(high_hue_ratio, 4),
        "sclera_contrast_a": round(sclera_contrast_a, 4),
        "color_entropy_a": round(color_entropy_a, 4),
        "vessel_gradient_mean": round(vessel_gradient_mean, 4),
        "vessel_gradient_p90": round(vessel_gradient_p90, 4),
        "laplacian_energy_g": round(laplacian_energy_g, 4),
    }

    if age_years is not None:
        feats["meta_age_years"] = round(float(age_years), 3)
    if sex is not None:
        feats["meta_is_male"] = 1.0 if sex.strip().upper() == "M" else 0.0

    return feats
