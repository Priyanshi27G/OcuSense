"""Export trained ocusense-v1.0.0 models (HGB trees + fused CNN weights + WHO/advice) for standalone Android."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "src"))

from hemolens_core.cnn_regressor import ConjunctivaCNNRegressor  # noqa: E402

MODEL_DIR = REPO_ROOT / "ml" / "artifacts" / "model_store" / "ocusense-v1.0.0"
SAMPLES_SRC = REPO_ROOT / "backend" / "app" / "assets" / "samples"
DIET_YAML = REPO_ROOT / "backend" / "app" / "assets" / "diet_advice.yaml"
WHO_YAML = REPO_ROOT / "ml" / "configs" / "who_thresholds.yaml"

OUT_MODELS_DIR = REPO_ROOT / "frontend" / "public" / "models"
OUT_SAMPLES_DIR = REPO_ROOT / "frontend" / "public" / "samples"


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d parameters into Conv2d weight & bias for exact fast mobile inference."""
    w = conv.weight.detach().cpu().numpy().astype(np.float32)  # (out_c, in_c, kH, kW)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float32)
        if conv.bias is not None
        else np.zeros(w.shape[0], dtype=np.float32)
    )
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    eps = float(bn.eps)

    scale = gamma / np.sqrt(var + eps)
    w_fused = w * scale[:, None, None, None]
    b_fused = (b - mean) * scale + beta
    return w_fused.astype(np.float32), b_fused.astype(np.float32)


def export_hgb_trees(tab_obj: dict) -> dict:
    """Serialize all HistGradientBoostingRegressor trees and median imputer statistics."""
    pipe = tab_obj["pipeline"]
    imp = pipe.named_steps["imp"]
    hgb = pipe.named_steps["reg"]

    medians = [round(float(v), 6) for v in imp.statistics_.tolist()]
    baseline = float(np.asarray(hgb._baseline_prediction).reshape(-1)[0])

    trees: list[dict] = []
    for iter_preds in hgb._predictors:
        pred = iter_preds[0]
        nodes = pred.nodes
        trees.append(
            {
                "f": [int(n["feature_idx"]) for n in nodes],
                "t": [round(float(n["num_threshold"]), 6) for n in nodes],
                "l": [int(n["left"]) for n in nodes],
                "r": [int(n["right"]) for n in nodes],
                "leaf": [int(n["is_leaf"]) for n in nodes],
                "v": [round(float(n["value"]), 6) for n in nodes],
                "m": [int(n["missing_go_to_left"]) for n in nodes],
            }
        )

    return {
        "feature_columns": list(tab_obj["feature_columns"]),
        "feature_baselines": dict(tab_obj.get("feature_baselines", {})),
        "imputer_medians": medians,
        "baseline": round(baseline, 6),
        "trees": trees,
    }


def export_fused_cnn(cnn_path: Path, out_bin: Path) -> dict:
    """Export BatchNorm-fused Conv2d + Linear weights of ConjunctivaCNNRegressor as Float32 binary."""
    model = ConjunctivaCNNRegressor(in_channels=3, base_ch=16)
    model.load_state_dict(torch.load(cnn_path, map_location="cpu", weights_only=True))
    model.eval()

    # Exact layer indices in ConjunctivaCNNRegressor.features Sequential:
    # (0,1)=conv1+bn1 -> pool -> (4,5)=conv2+bn2 -> pool -> (8,9)=conv3+bn3 -> (11,12)=conv4+bn4
    conv_pairs = [(0, 1, True), (4, 5, True), (8, 9, False), (11, 12, False)]
    chunks: list[np.ndarray] = []
    manifest_layers: list[dict] = []
    offset = 0

    for conv_idx, bn_idx, has_pool in conv_pairs:
        conv = model.features[conv_idx]
        bn = model.features[bn_idx]
        assert isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d)
        wf, bf = fuse_conv_bn(conv, bn)
        w_flat = wf.reshape(-1)
        b_flat = bf.reshape(-1)
        manifest_layers.append(
            {
                "type": "conv3x3_relu",
                "in_ch": int(wf.shape[1]),
                "out_ch": int(wf.shape[0]),
                "pool2": has_pool,
                "w_offset": offset,
                "w_len": int(w_flat.size),
                "b_offset": offset + int(w_flat.size),
                "b_len": int(b_flat.size),
            }
        )
        chunks.extend([w_flat, b_flat])
        offset += int(w_flat.size + b_flat.size)

    hw = model.head.weight.detach().cpu().numpy().astype(np.float32).reshape(-1)
    hb = model.head.bias.detach().cpu().numpy().astype(np.float32).reshape(-1)
    head_meta = {
        "in_features": int(hw.size),
        "w_offset": offset,
        "w_len": int(hw.size),
        "b_offset": offset + int(hw.size),
        "b_len": int(hb.size),
    }
    chunks.extend([hw, hb])
    all_floats = np.concatenate(chunks, axis=0).astype("<f4")
    out_bin.write_bytes(all_floats.tobytes())

    # Numerical verification against PyTorch model on random input
    rng = np.random.default_rng(7)
    x_np = rng.uniform(0.0, 1.0, size=(1, 3, 96, 96)).astype(np.float32)
    with torch.no_grad():
        pt_out = float(model(torch.from_numpy(x_np)).item())

    # Verify fused Conv+BN math in numpy
    cur = x_np[0]  # (C, H, W)
    for lyr in manifest_layers:
        w = all_floats[lyr["w_offset"] : lyr["w_offset"] + lyr["w_len"]].reshape(
            lyr["out_ch"], lyr["in_ch"], 3, 3
        )
        b = all_floats[lyr["b_offset"] : lyr["b_offset"] + lyr["b_len"]]
        cur_t = torch.nn.functional.conv2d(
            torch.from_numpy(cur[None, ...]),
            torch.from_numpy(w),
            torch.from_numpy(b),
            padding=1,
        )
        cur_t = torch.relu(cur_t)
        if lyr["pool2"]:
            cur_t = torch.nn.functional.max_pool2d(cur_t, 2)
        cur = cur_t[0].numpy()

    pooled = cur.mean(axis=(1, 2))
    fused_out = float(np.dot(pooled, hw) + hb[0])
    diff = abs(pt_out - fused_out)
    assert diff < 1e-4, f"Fused CNN verification failed: diff={diff}"
    print(f"Fused CNN verified: PyTorch={pt_out:.6f}, Fused={fused_out:.6f}, diff={diff:.2e}, floats={all_floats.size}")

    return {"input_size": 96, "total_floats": int(all_floats.size), "layers": manifest_layers, "head": head_meta}


def main() -> None:
    OUT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    tab_obj = joblib.load(MODEL_DIR / "tabular_pipeline.joblib")
    who_cfg = yaml.safe_load(WHO_YAML.read_text(encoding="utf-8"))
    diet_cfg = yaml.safe_load(DIET_YAML.read_text(encoding="utf-8"))

    hgb_export = export_hgb_trees(tab_obj)
    cnn_export = export_fused_cnn(MODEL_DIR / "cnn_regressor.pt", OUT_MODELS_DIR / "cnn_weights.bin")

    bundle = {
        "version": metadata.get("version", "ocusense-v1.0.0"),
        "ensemble": metadata.get("ensemble", {"w_tab": 0.6, "w_cnn": 0.4, "cnn_input_size": 96}),
        "conformal": metadata.get("conformal", {"target_confidence": 0.9, "q90_half_width": 3.101}),
        "metrics_summary": {
            "locked_test_metrics": metadata.get("locked_test_metrics", {}),
            "segmentation_metrics": {
                k: v for k, v in metadata.get("segmentation_metrics", {}).items() if k != "history"
            },
            "dataset": metadata.get("dataset", {}),
        },
        "hgb": hgb_export,
        "cnn": cnn_export,
        "who_thresholds": who_cfg,
        "diet_advice": diet_cfg,
    }

    out_json = OUT_MODELS_DIR / "ocusense_mobile_bundle.json"
    out_json.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")

    # Copy real held-out clinical samples into frontend/public/samples/
    for fname in ("clinical_anemic.png", "clinical_normal.png", "clinical_fulleye.jpg", "samples_meta.json"):
        src = SAMPLES_SRC / fname
        if src.exists():
            shutil.copy2(src, OUT_SAMPLES_DIR / fname)

    print(
        f"Exported standalone mobile bundle: {out_json.name} ({out_json.stat().st_size / 1024:.1f} KB), "
        f"cnn_weights.bin ({(OUT_MODELS_DIR / 'cnn_weights.bin').stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
