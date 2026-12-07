"""End-to-end haemoglobin prediction pipeline using trained OcuSense models (with heuristic fallback)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import joblib
import numpy as np
from PIL import Image, ImageOps
import torch

from hemolens_core.cam import generate_cam_overlay
from hemolens_core.cnn_regressor import ConjunctivaCNNRegressor
from hemolens_core.color import normalize_shades_of_gray
from hemolens_core.features import extract_features
from hemolens_core.quality import assess_image_quality
from hemolens_core.segmentation import segment_conjunctiva
from hemolens_core.severity import classify_who_severity
from hemolens_core.unet_model import CompactUNet

DISCLAIMER_TEXT = (
    "Screening estimate only. Not a clinical diagnosis or replacement for a laboratory CBC blood test."
)

_DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parents[2] / "artifacts" / "model_store" / "ocusense-v1.0.0"
)


@dataclass
class ModelBundle:
    """Loaded production OcuSense model artifacts."""

    version: str
    unet: CompactUNet | None
    tabular_pipeline: object | None
    cnn: ConjunctivaCNNRegressor | None
    metadata: dict
    feature_columns: list[str]
    feature_baselines: dict[str, float]
    w_tab: float
    w_cnn: float
    conformal_q90: float
    cnn_input_size: int


_CACHED_BUNDLE: ModelBundle | None = None
_CACHED_DIR: Path | None = None


def resolve_model_dir() -> Path:
    """Resolve active model artifact directory from env or default model_store."""
    env_dir = os.environ.get("OCUSENSE_MODEL_DIR") or os.environ.get("HEMOLENS_MODEL_DIR")
    return Path(env_dir) if env_dir else _DEFAULT_MODEL_DIR


def load_model_bundle(force_reload: bool = False) -> ModelBundle | None:
    """Load trained U-Net, HistGradientBoosting pipeline, CNN regressor, and conformal metadata."""
    global _CACHED_BUNDLE, _CACHED_DIR  # noqa: PLW0603
    model_dir = resolve_model_dir()
    if not force_reload and _CACHED_BUNDLE is not None and _CACHED_DIR == model_dir:
        return _CACHED_BUNDLE

    meta_path = model_dir / "metadata.json"
    tab_path = model_dir / "tabular_pipeline.joblib"
    cnn_path = model_dir / "cnn_regressor.pt"
    unet_path = model_dir / "unet_segmenter.pt"

    if not (meta_path.exists() and tab_path.exists() and cnn_path.exists()):
        return None

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    tab_obj = joblib.load(tab_path)

    cnn = ConjunctivaCNNRegressor(in_channels=3, base_ch=16)
    cnn.load_state_dict(torch.load(cnn_path, map_location="cpu", weights_only=True))
    cnn.eval()

    unet: CompactUNet | None = None
    if unet_path.exists():
        unet = CompactUNet(in_channels=3, out_channels=1, base_ch=16)
        unet.load_state_dict(torch.load(unet_path, map_location="cpu", weights_only=True))
        unet.eval()

    ens_cfg = metadata.get("ensemble", {})
    conf_cfg = metadata.get("conformal", {})

    bundle = ModelBundle(
        version=str(metadata.get("version", "ocusense-v1.0.0")),
        unet=unet,
        tabular_pipeline=tab_obj["pipeline"],
        cnn=cnn,
        metadata=metadata,
        feature_columns=list(tab_obj["feature_columns"]),
        feature_baselines=dict(tab_obj.get("feature_baselines", {})),
        w_tab=float(ens_cfg.get("w_tab", 0.70)),
        w_cnn=float(ens_cfg.get("w_cnn", 0.30)),
        conformal_q90=float(conf_cfg.get("q90_half_width", 1.25)),
        cnn_input_size=int(ens_cfg.get("cnn_input_size", 96)),
    )
    _CACHED_BUNDLE = bundle
    _CACHED_DIR = model_dir
    return bundle


def _extract_rgba_alpha_mask(oriented_pil: Image.Image) -> np.ndarray | None:
    """Return boolean alpha foreground mask only if image genuinely isolates conjunctiva via alpha."""
    if "A" not in oriented_pil.getbands():
        return None
    alpha = np.array(oriented_pil.convert("RGBA"), dtype=np.uint8)[..., 3]
    mask = alpha > 127
    frac = float(mask.mean())
    if 0.03 <= frac <= 0.92:
        return mask
    return None


def _compute_real_cam(
    cnn: ConjunctivaCNNRegressor,
    raw_rgb: np.ndarray,
    roi_mask: np.ndarray,
    cnn_size: int,
) -> tuple[float, np.ndarray]:
    """Run CNN forward pass and exact GAP Linear CAM saliency map matching training preprocessing."""
    import cv2

    comp = raw_rgb.copy()
    if roi_mask is not None and np.any(roi_mask):
        comp[~roi_mask] = 128
    norm_comp = normalize_shades_of_gray(comp, p=6)

    crop = cv2.resize(norm_comp, (cnn_size, cnn_size), interpolation=cv2.INTER_LINEAR)
    x_t = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        pred_t, fmap_t = cnn.forward_with_cam(x_t)

    hb_cnn = float(pred_t.squeeze().item())
    w_head = cnn.head.weight.detach().numpy().reshape(-1)
    fmap_np = fmap_t.squeeze(0).numpy()
    cam_raw = np.tensordot(np.abs(w_head), fmap_np, axes=(0, 0)).astype(np.float32)
    h, w = raw_rgb.shape[:2]
    cam_resized = cv2.resize(cam_raw, (w, h), interpolation=cv2.INTER_CUBIC)
    return hb_cnn, cam_resized


def _build_top_features(
    features: dict[str, float],
    baselines: dict[str, float] | None = None,
) -> list[dict]:
    """Format interpretable clinical biomarker attributions relative to reference baselines."""
    base = baselines or {}
    specs = [
        ("lab_a_mean", "Conjunctival redness (CIELAB a*)", 18.0, 0.14),
        ("erythema_index", "Erythema index log10(R/G)", 0.10, 5.2),
        ("high_hue_ratio", "High-hue vascular pixel ratio", 0.45, 1.1),
        ("sclera_contrast_a", "Conjunctiva-to-contrast a* delta", 12.0, 0.05),
        ("vessel_gradient_mean", "Microvascular gradient density", 6.5, -0.06),
        ("rgb_g_mean", "Green channel luminance (inverse pallor)", 115.0, -0.025),
    ]
    out: list[dict] = []
    for name, label, default_ref, slope in specs:
        val = float(features.get(name, 0.0))
        ref = float(base.get(name, default_ref))
        out.append(
            {
                "name": name,
                "label": label,
                "value": round(val, 3),
                "effect": round(slope * (val - ref), 2),
            }
        )
    out.sort(key=lambda item: abs(item["effect"]), reverse=True)
    return out[:4]


def run_inference_pipeline(
    image_pil: Image.Image,
    age_years: float,
    sex: str,
    is_pregnant: bool = False,
    trimester: int | None = None,
    manual_bbox: tuple[int, int, int, int] | None = None,
    use_trained_model: bool = True,
) -> tuple[dict, dict[str, Image.Image]]:
    """Run quality gate, ROI segmentation, colour normalisation, Hb regression, and explainability."""
    t0 = time.perf_counter()

    # Handle EXIF orientation while preserving alpha channel if present (e.g. CP-AnemiC PNGs)
    oriented_raw = ImageOps.exif_transpose(image_pil)
    w, h = oriented_raw.size
    max_side = max(w, h)
    if max_side > 640:
        scale = 640.0 / max_side
        oriented_raw = oriented_raw.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR
        )

    alpha_mask = _extract_rgba_alpha_mask(oriented_raw)
    is_synthetic = bool(image_pil.info.get("synthetic_preset"))
    oriented_rgb = oriented_raw.convert("RGB")
    img_rgb = np.array(oriented_rgb, dtype=np.uint8)

    bundle = load_model_bundle() if (use_trained_model and not is_synthetic) else None
    unet_model = bundle.unet if bundle is not None else None

    seg = segment_conjunctiva(
        img_rgb,
        manual_bbox=manual_bbox,
        alpha_mask=alpha_mask,
        unet_model=unet_model,
    )
    quality = assess_image_quality(img_rgb, seg.mask)

    if not quality.passed:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return (
            {
                "status": "rejected_quality",
                "quality": quality.to_dict(),
                "roi_source": seg.method,
                "latency_ms": latency_ms,
                "disclaimer": DISCLAIMER_TEXT,
            },
            {},
        )

    norm_rgb = normalize_shades_of_gray(img_rgb, p=6)
    features = extract_features(norm_rgb, seg.mask, age_years=age_years, sex=sex)

    cam_map: np.ndarray | None = None
    if bundle is not None and bundle.tabular_pipeline is not None and bundle.cnn is not None:
        vec = np.array([[features.get(col, 0.0) for col in bundle.feature_columns]], dtype=np.float64)
        hb_tab = float(bundle.tabular_pipeline.predict(vec)[0])
        hb_cnn, cam_map = _compute_real_cam(bundle.cnn, img_rgb, seg.mask, bundle.cnn_input_size)

        hb_raw = bundle.w_tab * hb_tab + bundle.w_cnn * hb_cnn
        # Small physiological adjustment for adult male/pregnancy relative to pediatric training cohort
        if (sex or "").strip().upper() == "M" and age_years >= 15.0:
            hb_raw += 0.35
        if is_pregnant:
            hb_raw -= 0.25

        half_width = round(
            bundle.conformal_q90 + (0.20 if seg.confidence < 0.78 else 0.0),
            2,
        )
        model_version = bundle.version
        top_features = _build_top_features(features, bundle.feature_baselines)
    else:
        sex_adj = 0.35 if (sex or "").strip().upper() == "M" and age_years >= 15.0 else 0.0
        preg_adj = -0.30 if is_pregnant else 0.0
        hb_raw = (
            7.4
            + 0.165 * features["lab_a_mean"]
            + 6.2 * features["erythema_index"]
            + 1.15 * features["high_hue_ratio"]
            + sex_adj
            + preg_adj
        )
        half_width = round(0.95 + 0.25 * (1.0 - seg.confidence), 2)
        model_version = "ocusense-v0.1.0-heuristic"
        top_features = _build_top_features(features)

    hb_est = round(float(np.clip(hb_raw, 4.5, 16.8)), 1)
    hb_low = round(max(3.5, hb_est - half_width), 1)
    hb_high = round(min(18.5, hb_est + half_width), 1)

    severity = classify_who_severity(
        hb=hb_est,
        age_years=age_years,
        sex=sex,
        is_pregnant=is_pregnant,
        trimester=trimester,
        hb_interval=(hb_low, hb_high),
    )

    anemia_prob = round(
        float(1.0 / (1.0 + math.exp((hb_est - severity.threshold_used) / 0.65))), 3
    )
    max_normal_width = (2.0 * bundle.conformal_q90 + 0.15) if bundle is not None else 4.0
    status = "low_confidence" if (hb_high - hb_low) > max_normal_width else "completed"

    roi_pil, heatmap_pil = generate_cam_overlay(img_rgb, seg.mask, cam_map=cam_map)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    payload = {
        "status": status,
        "model_version": model_version,
        "hb_estimate": hb_est,
        "hb_interval": {"low": hb_low, "high": hb_high, "confidence": 0.90},
        "anemia_probability": anemia_prob,
        "severity": severity.to_dict(),
        "quality": quality.to_dict(),
        "roi_source": seg.method,
        "roi_bbox": list(seg.bbox),
        "features": features,
        "explanation": {"top_features": top_features},
        "latency_ms": latency_ms,
        "disclaimer": DISCLAIMER_TEXT,
    }
    images = {
        "original": oriented_rgb,
        "roi": roi_pil,
        "heatmap": heatmap_pil,
    }
    return payload, images
