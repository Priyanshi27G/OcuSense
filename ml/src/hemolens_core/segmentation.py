"""Conjunctiva ROI segmentation (U-Net, classical OpenCV Otsu, alpha-mask, and manual fallback)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hemolens_core.color import rgb_to_lab


@dataclass
class SegmentationResult:
    """Result of palpebral conjunctiva region segmentation."""

    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    coverage: float
    confidence: float
    method: str


def _elliptical_mask(h: int, w: int, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Create a boolean elliptical mask inscribed in (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(w - 2, int(x1)))
    y1 = max(0, min(h - 2, int(y1)))
    x2 = max(x1 + 2, min(w, int(x2)))
    y2 = max(y1 + 2, min(h, int(y2)))

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rx = max(1.0, 0.5 * (x2 - x1))
    ry = max(1.0, 0.5 * (y2 - y1))

    yy, xx = np.ogrid[:h, :w]
    return (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0


def _bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Compute tight (x1, y1, x2, y2) bounding box of True pixels in mask."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        h, w = mask.shape
        return (int(0.25 * w), int(0.55 * h), int(0.75 * w), int(0.75 * h))
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def segment_classical_opencv(image_rgb: np.ndarray) -> SegmentationResult:
    """Classical OpenCV CIELAB a*-channel Otsu thresholding + morphological baseline."""
    import cv2

    h, w = image_rgb.shape[:2]
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    a_chan = lab[..., 1]

    # Restrict candidate region to lower-middle eye band
    yy, xx = np.mgrid[:h, :w]
    prior = (yy >= int(0.35 * h)) & (yy <= int(0.88 * h)) & (xx >= int(0.12 * w)) & (xx <= int(0.88 * w))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    a_enh = clahe.apply(a_chan)
    masked_vals = a_enh[prior]
    if masked_vals.size > 0:
        otsu_thr, _ = cv2.threshold(masked_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bin_mask = ((a_enh >= otsu_thr) & prior).astype(np.uint8)
    else:
        bin_mask = np.zeros((h, w), dtype=np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = labels == largest
    else:
        mask = _elliptical_mask(h, w, (int(0.24 * w), int(0.54 * h), int(0.76 * w), int(0.76 * h)))

    coverage = float(np.mean(mask))
    return SegmentationResult(
        mask=mask,
        bbox=_bbox_from_mask(mask),
        coverage=round(coverage, 4),
        confidence=0.72,
        method="classical_opencv",
    )


def segment_with_unet(
    image_rgb: np.ndarray, unet_model: object, input_size: int = 160
) -> SegmentationResult:
    """Run trained PyTorch CompactUNet on RGB image and keep largest connected component."""
    import cv2
    import torch

    h, w = image_rgb.shape[:2]
    resized = cv2.resize(image_rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        logits = unet_model(tensor)
        probs_small = torch.sigmoid(logits).squeeze().cpu().numpy()

    probs = cv2.resize(probs_small, (w, h), interpolation=cv2.INTER_LINEAR)
    raw_mask = (probs >= 0.5).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = labels == largest
    else:
        mask = raw_mask.astype(bool)

    coverage = float(np.mean(mask))
    if coverage < 0.015 or coverage > 0.60:
        return segment_conjunctiva_heuristic(image_rgb)

    mean_prob = float(np.mean(probs[mask])) if np.any(mask) else 0.75
    return SegmentationResult(
        mask=mask,
        bbox=_bbox_from_mask(mask),
        coverage=round(coverage, 4),
        confidence=round(float(np.clip(mean_prob, 0.65, 0.99)), 3),
        method="unet_v1",
    )


def segment_conjunctiva_heuristic(image_rgb: np.ndarray) -> SegmentationResult:
    """Anatomical spatial-prior CIELAB redness fallback segmenter."""
    h, w = image_rgb.shape[:2]
    lab = rgb_to_lab(image_rgb)
    a_chan = lab[..., 1]

    yy, xx = np.mgrid[:h, :w]
    y_norm = yy / max(1.0, float(h))
    x_norm = xx / max(1.0, float(w))

    prior_box = (y_norm >= 0.42) & (y_norm <= 0.82) & (x_norm >= 0.18) & (x_norm <= 0.82)
    gaussian_prior = np.exp(-(((y_norm - 0.64) / 0.13) ** 2 + ((x_norm - 0.50) / 0.24) ** 2))

    score_map = np.maximum(a_chan + 5.0, 0.0) * gaussian_prior
    prior_scores = score_map[prior_box]
    thresh = float(np.percentile(prior_scores, 75)) if prior_scores.size > 0 else 0.0
    candidate = prior_box & (score_map >= thresh) & (a_chan > 2.0)

    coverage = float(np.mean(candidate))
    if 0.02 <= coverage <= 0.35:
        mask = candidate
        roi_mean_a = float(np.mean(a_chan[mask]))
        bg_mean_a = float(np.mean(a_chan[prior_box & (~mask)])) if np.any(prior_box & (~mask)) else 0.0
        sep = max(0.0, roi_mean_a - bg_mean_a)
        confidence = float(np.clip(0.72 + 0.015 * sep, 0.72, 0.96))
    else:
        fallback_bbox = (int(0.24 * w), int(0.54 * h), int(0.76 * w), int(0.76 * h))
        mask = _elliptical_mask(h, w, fallback_bbox)
        coverage = float(np.mean(mask))
        confidence = 0.78

    return SegmentationResult(
        mask=mask,
        bbox=_bbox_from_mask(mask),
        coverage=round(coverage, 4),
        confidence=round(confidence, 3),
        method="auto_hybrid_roi",
    )


def segment_conjunctiva(
    image_rgb: np.ndarray,
    manual_bbox: tuple[int, int, int, int] | None = None,
    alpha_mask: np.ndarray | None = None,
    unet_model: object | None = None,
) -> SegmentationResult:
    """Segment the lower palpebral conjunctiva via manual box, RGBA alpha, U-Net, or heuristic."""
    h, w = image_rgb.shape[:2]

    if manual_bbox is not None:
        mask = _elliptical_mask(h, w, manual_bbox)
        coverage = float(np.mean(mask))
        return SegmentationResult(
            mask=mask,
            bbox=_bbox_from_mask(mask),
            coverage=round(coverage, 4),
            confidence=0.95,
            method="manual",
        )

    if alpha_mask is not None:
        if alpha_mask.dtype == np.bool_ or alpha_mask.max() <= 1:
            fg = alpha_mask.astype(bool)
        else:
            fg = alpha_mask > 127
        cov = float(np.mean(fg))
        if 0.02 <= cov <= 0.95:
            return SegmentationResult(
                mask=fg,
                bbox=_bbox_from_mask(fg),
                coverage=round(cov, 4),
                confidence=0.96,
                method="alpha_foreground",
            )

    if unet_model is not None:
        return segment_with_unet(image_rgb, unet_model)

    return segment_conjunctiva_heuristic(image_rgb)
