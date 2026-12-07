"""Explainable CAM attention heatmap overlay and ROI visualization utilities."""

from __future__ import annotations

import numpy as np
from PIL import Image

from hemolens_core.color import rgb_to_lab


def _jet_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Map scalar array in [0, 1] to a 4-stop RGB jet-like colormap (uint8)."""
    v = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def generate_cam_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    cam_map: np.ndarray | None = None,
) -> tuple[Image.Image, Image.Image]:
    """Generate (roi_crop_pil, cam_heatmap_overlay_pil) from RGB image, mask, and optional CNN CAM."""
    h, w = image_rgb.shape[:2]
    mask_bool = mask.astype(bool)

    ys, xs = np.where(mask_bool)
    if ys.size > 0:
        pad_y = max(12, int(0.08 * h))
        pad_x = max(16, int(0.08 * w))
        y1 = max(0, int(ys.min()) - pad_y)
        y2 = min(h, int(ys.max()) + pad_y)
        x1 = max(0, int(xs.min()) - pad_x)
        x2 = min(w, int(xs.max()) + pad_x)
    else:
        y1, y2, x1, x2 = int(0.45 * h), int(0.85 * h), int(0.18 * w), int(0.82 * w)

    # ROI crop image with cyan contour around segmented mask
    roi_vis = image_rgb.astype(np.float64).copy()
    roi_vis[~mask_bool] *= 0.45
    padded = np.pad(mask_bool, 1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    boundary = mask_bool & (~eroded)
    roi_vis[boundary] = np.array([34.0, 211.0, 238.0])
    roi_crop_arr = np.clip(roi_vis[y1:y2, x1:x2], 0, 255).astype(np.uint8)
    roi_crop_pil = Image.fromarray(roi_crop_arr, mode="RGB")

    if cam_map is not None and cam_map.shape[:2] == (h, w):
        cmax = float(np.max(cam_map))
        att_norm = np.clip(cam_map / cmax, 0.0, 1.0) if cmax > 1e-6 else np.zeros((h, w))
    else:
        lab = rgb_to_lab(image_rgb)
        a_chan = lab[..., 1]
        green = image_rgb[..., 1].astype(np.float64)
        gy, gx = np.gradient(green)
        grad_mag = np.hypot(gx, gy)

        a_norm = np.clip((a_chan - 0.0) / 40.0, 0.0, 1.0)
        g_p95 = max(1.0, float(np.percentile(grad_mag, 95)))
        grad_norm = np.clip(grad_mag / g_p95, 0.0, 1.0)

        yy, xx = np.mgrid[:h, :w]
        cy = float(np.mean(ys)) if ys.size > 0 else 0.64 * h
        cx = float(np.mean(xs)) if xs.size > 0 else 0.50 * w
        rx = max(20.0, 0.5 * (x2 - x1))
        ry = max(15.0, 0.5 * (y2 - y1))
        soft_envelope = np.exp(-0.5 * (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2))

        raw_att = (0.65 * a_norm + 0.35 * grad_norm) * np.where(mask_bool, 1.0, 0.35 * soft_envelope)
        max_att = float(np.max(raw_att))
        att_norm = raw_att / max_att if max_att > 1e-6 else np.zeros((h, w), dtype=np.float64)

    jet_rgb = _jet_colormap(att_norm).astype(np.float64)
    dark_orig = image_rgb.astype(np.float64) * 0.58
    alpha = 0.48 * np.clip(att_norm[..., None] + 0.12, 0.0, 1.0)
    blended = dark_orig * (1.0 - alpha) + jet_rgb * alpha
    blended[boundary] = np.array([56.0, 239.0, 255.0])
    heatmap_overlay_pil = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")

    return roi_crop_pil, heatmap_overlay_pil
