"""Train Hb regression ensemble, run CV/ablation benchmarks, calibrate conformal intervals, and export figures."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import (
    auc,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "src"))

from hemolens_core.cam import generate_cam_overlay  # noqa: E402
from hemolens_core.cnn_regressor import ConjunctivaCNNRegressor  # noqa: E402
from hemolens_core.color import normalize_shades_of_gray  # noqa: E402
from hemolens_core.features import extract_features  # noqa: E402
from hemolens_core.segmentation import segment_conjunctiva  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "ml" / "data" / "cp_anemic_manifest.csv"
ARTIFACT_DIR = REPO_ROOT / "ml" / "artifacts" / "model_store" / "ocusense-v1.0.0"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

CNN_SIZE = 96


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_cp_sample(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load RGB image, binary conjunctiva mask, and grey-composited 96x96 normalized CNN tensor input."""
    img_path = REPO_ROOT / row["image_path"]
    with Image.open(img_path) as im:
        rgba = im.convert("RGBA")
        arr = np.array(rgba, dtype=np.uint8)

    alpha = arr[..., 3]
    alpha_frac = float((alpha > 127).mean())
    raw_rgb = arr[..., :3]
    if 0.03 <= alpha_frac <= 0.92:
        mask = alpha > 127
        # Composite transparent surround onto neutral grey so CNN focuses on tissue chrominance
        comp_rgb = raw_rgb.copy()
        comp_rgb[~mask] = 128
    else:
        seg = segment_conjunctiva(raw_rgb)
        mask = seg.mask
        comp_rgb = raw_rgb.copy()

    norm_rgb = normalize_shades_of_gray(raw_rgb, p=6)
    norm_comp = normalize_shades_of_gray(comp_rgb, p=6)
    cnn_img = cv2.resize(norm_comp, (CNN_SIZE, CNN_SIZE), interpolation=cv2.INTER_LINEAR)
    return raw_rgb, norm_rgb, mask, cnn_img


def train_cnn_fold(
    x_train_u8: np.ndarray,
    y_train: np.ndarray,
    x_val_u8: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 24,
    seed: int = 42,
) -> ConjunctivaCNNRegressor:
    """Train ConjunctivaCNNRegressor on CPU with mild geometric/photometric augmentation."""
    set_seed(seed)
    model = ConjunctivaCNNRegressor(in_channels=3, base_ch=16)

    # Bias output head near training mean for rapid stable convergence
    with torch.no_grad():
        model.head.bias.fill_(float(np.mean(y_train)))

    x_tr = torch.from_numpy(x_train_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    y_tr = torch.from_numpy(y_train.astype(np.float32)[:, None])
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=24, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.8)

    best_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if x_val_u8 is not None and y_val is not None:
        x_va = torch.from_numpy(x_val_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        y_va_np = y_val.astype(np.float32)

    for _epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            # Random horizontal flip batch-wise
            if random.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
            # Mild brightness scale preserving color ratios
            scale = torch.empty((xb.shape[0], 1, 1, 1)).uniform_(0.90, 1.10)
            xb_aug = torch.clamp(xb * scale, 0.0, 1.0)
            optimizer.zero_grad()
            pred = model(xb_aug)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if x_val_u8 is not None and y_val is not None:
            model.eval()
            with torch.no_grad():
                val_pred = model(x_va).squeeze(1).numpy()
            val_mae = float(np.mean(np.abs(val_pred - y_va_np)))
            if val_mae < best_loss:
                best_loss = val_mae
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_cnn(model: ConjunctivaCNNRegressor, x_u8: np.ndarray) -> np.ndarray:
    x_t = torch.from_numpy(x_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    with torch.no_grad():
        return model(x_t).squeeze(1).numpy()


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    pear = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-6 else 0.0
    within_1 = float(np.mean(np.abs(y_true - y_pred) <= 1.0))
    within_1_5 = float(np.mean(np.abs(y_true - y_pred) <= 1.5))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "pearson_r": round(pear, 4),
        "within_1_g_dl": round(within_1, 4),
        "within_1_5_g_dl": round(within_1_5, 4),
    }


def make_tabular_models(random_state: int = 42) -> dict[str, Pipeline]:
    return {
        "DummyMean": Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", DummyRegressor(strategy="mean"))]),
        "Ridge": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", Ridge(alpha=20.0))]),
        "ElasticNet": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", ElasticNet(alpha=0.08, l1_ratio=0.5, max_iter=3000, random_state=random_state))]),
        "SVR_RBF": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", SVR(C=2.5, epsilon=0.3))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", RandomForestRegressor(n_estimators=220, max_depth=8, min_samples_leaf=5, random_state=random_state, n_jobs=-1))]),
        "ExtraTrees": Pipeline([("imp", SimpleImputer(strategy="median")), ("reg", ExtraTreesRegressor(n_estimators=220, max_depth=9, min_samples_leaf=4, random_state=random_state, n_jobs=-1))]),
        "HistGradientBoosting": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_depth=4, min_samples_leaf=14, l2_regularization=2.0, random_state=random_state)),
        ]),
    }


def main() -> None:
    t_start = time.perf_counter()
    set_seed(42)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with MANIFEST_PATH.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    print(f"Extracting color, pallor & microvascular features for {len(rows)} clinical CP-AnemiC images...")
    raw_feat_dicts: list[dict[str, float]] = []
    norm_feat_dicts: list[dict[str, float]] = []
    cnn_imgs: list[np.ndarray] = []
    hb_list: list[float] = []
    anemic_cls_list: list[int] = []
    age_y_list: list[float] = []
    folds: list[int] = []
    splits: list[str] = []
    regions: list[str] = []
    sample_ids: list[str] = []

    for r in rows:
        raw_rgb, norm_rgb, mask, cnn_img = load_cp_sample(r)
        age_y = float(r["age_years"])
        sex = r["sex"]
        f_raw = extract_features(raw_rgb, mask, age_years=age_y, sex=sex)
        f_norm = extract_features(norm_rgb, mask, age_years=age_y, sex=sex)

        raw_feat_dicts.append(f_raw)
        norm_feat_dicts.append(f_norm)
        cnn_imgs.append(cnn_img)
        hb_list.append(float(r["hb"]))
        anemic_cls_list.append(int(r["anemic_clinical"]))
        age_y_list.append(age_y)
        folds.append(int(r["fold"]))
        splits.append(r["split"])
        regions.append(r["region"] or "Unknown")
        sample_ids.append(r["sample_id"])

    feat_cols = list(norm_feat_dicts[0].keys())
    X_norm = np.array([[d[k] for k in feat_cols] for d in norm_feat_dicts], dtype=np.float64)
    X_raw = np.array([[d[k] for k in feat_cols] for d in raw_feat_dicts], dtype=np.float64)
    X_cnn = np.stack(cnn_imgs, axis=0)
    y_all = np.array(hb_list, dtype=np.float64)
    y_anemic = np.array(anemic_cls_list, dtype=np.int32)
    age_arr = np.array(age_y_list, dtype=np.float64)
    folds_arr = np.array(folds, dtype=np.int32)
    splits_arr = np.array(splits)
    regions_arr = np.array(regions)

    train_mask = splits_arr == "train"
    test_mask = splits_arr == "test"

    # ---------------- Figure 1: EDA & Biomarker Correlation ----------------
    _plot_eda(y_all, y_anemic, age_arr, X_norm[:, feat_cols.index("lab_a_mean")], rows)

    # ---------------- Step A: 5-Fold CV Benchmark on train_mask ----------------
    print("Running 5-fold stratified CV benchmark on training split (n=%d)..." % int(train_mask.sum()))
    oof_preds: dict[str, np.ndarray] = {name: np.zeros(len(rows), dtype=np.float64) for name in make_tabular_models()}
    oof_preds["ConjunctivaCNN"] = np.zeros(len(rows), dtype=np.float64)

    for fold_id in range(5):
        va_idx = np.where((splits_arr == "train") & (folds_arr == fold_id))[0]
        tr_idx = np.where((splits_arr == "train") & (folds_arr != fold_id))[0]

        for name, model in make_tabular_models(42 + fold_id).items():
            model.fit(X_norm[tr_idx], y_all[tr_idx])
            oof_preds[name][va_idx] = model.predict(X_norm[va_idx])

        cnn_fold = train_cnn_fold(X_cnn[tr_idx], y_all[tr_idx], X_cnn[va_idx], y_all[va_idx], epochs=24, seed=100 + fold_id)
        oof_preds["ConjunctivaCNN"][va_idx] = predict_cnn(cnn_fold, X_cnn[va_idx])
        print(f"  Completed Fold {fold_id}/4 CV models (CNN MAE={mean_absolute_error(y_all[va_idx], oof_preds['ConjunctivaCNN'][va_idx]):.3f})")

    # Optimize hybrid blend weight on OOF validation predictions only
    hgb_oof = oof_preds["HistGradientBoosting"][train_mask]
    cnn_oof = oof_preds["ConjunctivaCNN"][train_mask]
    y_tr_all = y_all[train_mask]
    best_w, best_mae = 0.70, float("inf")
    for w_cand in [0.0, 0.25, 0.40, 0.50, 0.60, 0.70, 0.75, 0.85, 1.0]:
        blend = w_cand * hgb_oof + (1.0 - w_cand) * cnn_oof
        m_val = float(mean_absolute_error(y_tr_all, blend))
        if m_val < best_mae:
            best_mae = m_val
            best_w = w_cand

    oof_preds["HybridEnsemble"] = best_w * oof_preds["HistGradientBoosting"] + (1.0 - best_w) * oof_preds["ConjunctivaCNN"]

    cv_benchmark: dict[str, dict] = {}
    for name, pred_arr in oof_preds.items():
        m = compute_reg_metrics(y_tr_all, pred_arr[train_mask])
        if name == "HybridEnsemble":
            m["weight_hgb"] = best_w
            m["weight_cnn"] = round(1.0 - best_w, 2)
        cv_benchmark[name] = m
        print(f"  CV [{name:22s}] MAE={m['mae']:.3f} g/dL | RMSE={m['rmse']:.3f} | r={m['pearson_r']:.3f}")

    _plot_cv_benchmark(cv_benchmark)

    # ---------------- Step B: Ablation & Cross-Region Generalisation ----------------
    # 1. Raw vs Shades-of-Gray normalization on HGB CV
    oof_raw = np.zeros(len(rows), dtype=np.float64)
    for fold_id in range(5):
        va_idx = np.where((splits_arr == "train") & (folds_arr == fold_id))[0]
        tr_idx = np.where((splits_arr == "train") & (folds_arr != fold_id))[0]
        m_raw = make_tabular_models(42 + fold_id)["HistGradientBoosting"]
        m_raw.fit(X_raw[tr_idx], y_all[tr_idx])
        oof_raw[va_idx] = m_raw.predict(X_raw[va_idx])

    # 2. Feature subset ablations
    color_idx = [i for i, c in enumerate(feat_cols) if not c.startswith("vessel_") and not c.startswith("meta_")]
    color_tex_idx = [i for i, c in enumerate(feat_cols) if not c.startswith("meta_")]

    def _run_subset_cv(col_indices: list[int]) -> dict[str, float]:
        pred_sub = np.zeros(len(rows), dtype=np.float64)
        for fold_id in range(5):
            va_idx = np.where((splits_arr == "train") & (folds_arr == fold_id))[0]
            tr_idx = np.where((splits_arr == "train") & (folds_arr != fold_id))[0]
            mdl = make_tabular_models(42 + fold_id)["HistGradientBoosting"]
            mdl.fit(X_norm[tr_idx][:, col_indices], y_all[tr_idx])
            pred_sub[va_idx] = mdl.predict(X_norm[va_idx][:, col_indices])
        return compute_reg_metrics(y_tr_all, pred_sub[train_mask])

    abl_norm = {
        "raw_rgb_no_wb": compute_reg_metrics(y_tr_all, oof_raw[train_mask]),
        "shades_of_gray_p6": cv_benchmark["HistGradientBoosting"],
    }
    abl_features = {
        "color_pallor_only": _run_subset_cv(color_idx),
        "color_plus_texture": _run_subset_cv(color_tex_idx),
        "full_multimodal_features": cv_benchmark["HistGradientBoosting"],
    }

    # 3. Cross-Region Leave-One-Region-Out (LORO)
    unique_regions = sorted({r for r in regions_arr[train_mask] if np.sum(regions_arr[train_mask] == r) >= 20})
    cross_region: dict[str, dict] = {}
    for reg_name in unique_regions:
        va_idx = np.where((splits_arr == "train") & (regions_arr == reg_name))[0]
        tr_idx = np.where((splits_arr == "train") & (regions_arr != reg_name))[0]
        mdl = make_tabular_models(99)["HistGradientBoosting"]
        mdl.fit(X_norm[tr_idx], y_all[tr_idx])
        p_reg = mdl.predict(X_norm[va_idx])
        rm = compute_reg_metrics(y_all[va_idx], p_reg)
        rm["n_samples"] = int(len(va_idx))
        cross_region[reg_name] = rm

    _plot_ablations(abl_norm, abl_features, cross_region)

    # ---------------- Step C: Split Conformal Calibration on OOF ----------------
    oof_ens_train = oof_preds["HybridEnsemble"][train_mask]
    oof_abs_err = np.abs(y_tr_all - oof_ens_train)
    n_cal = len(oof_abs_err)
    q_level = min(0.99, math.ceil((n_cal + 1) * 0.90) / n_cal)
    conformal_q90 = round(float(np.quantile(oof_abs_err, q_level)), 3)
    print(f"Calibrated 90% Split Conformal half-width (OOF n={n_cal}): +/- {conformal_q90:.3f} g/dL")

    # ---------------- Step D: Train Final Artifacts & Lock Test Evaluation ----------------
    tr_full_idx = np.where(train_mask)[0]
    te_idx = np.where(test_mask)[0]

    final_tab = make_tabular_models(42)["HistGradientBoosting"]
    final_tab.fit(X_norm[tr_full_idx], y_all[tr_full_idx])

    # Internal 10% validation for CNN early stopping (strictly within train split!)
    rng = np.random.default_rng(42)
    perm_tr = rng.permutation(tr_full_idx)
    n_es = max(32, int(0.12 * len(perm_tr)))
    cnn_es_val = perm_tr[:n_es]
    cnn_es_tr = perm_tr[n_es:]
    final_cnn = train_cnn_fold(X_cnn[cnn_es_tr], y_all[cnn_es_tr], X_cnn[cnn_es_val], y_all[cnn_es_val], epochs=28, seed=42)

    # Evaluate on locked test set
    test_tab_pred = final_tab.predict(X_norm[te_idx])
    test_cnn_pred = predict_cnn(final_cnn, X_cnn[te_idx])
    test_ens_pred = best_w * test_tab_pred + (1.0 - best_w) * test_cnn_pred

    y_te = y_all[te_idx]
    y_te_cls = y_anemic[te_idx]

    test_metrics_tab = compute_reg_metrics(y_te, test_tab_pred)
    test_metrics_cnn = compute_reg_metrics(y_te, test_cnn_pred)
    test_metrics_ens = compute_reg_metrics(y_te, test_ens_pred)

    # Classification metrics (anemia probability / predicted score = -hb)
    fpr, tpr, thresholds = roc_curve(y_te_cls, -test_ens_pred)
    roc_auc = float(auc(fpr, tpr))
    prec_curve, rec_curve, _ = precision_recall_curve(y_te_cls, -test_ens_pred)
    pr_auc = float(auc(rec_curve, prec_curve))

    # Threshold at Youden J on clinical scale and fixed WHO-like screening threshold (Hb <= 11.2 g/dL)
    youden_idx = int(np.argmax(tpr - fpr))
    opt_hb_cutoff = float(-thresholds[youden_idx])
    pred_pos_youden = (test_ens_pred <= opt_hb_cutoff).astype(int)
    pred_pos_110 = (test_ens_pred < 11.0).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_te_cls, pred_pos_110).ravel()
    sens_110 = float(tp / max(1, tp + fn))
    spec_110 = float(tn / max(1, tn + fp))
    tn_y, fp_y, fn_y, tp_y = confusion_matrix(y_te_cls, pred_pos_youden).ravel()
    sens_y = float(tp_y / max(1, tp_y + fn_y))
    spec_y = float(tn_y / max(1, tn_y + fp_y))

    # Conformal coverage on locked test set
    lo_te = test_ens_pred - conformal_q90
    hi_te = test_ens_pred + conformal_q90
    test_coverage = float(np.mean((y_te >= lo_te) & (y_te <= hi_te)))

    print(
        f"LOCKED TEST (n={len(te_idx)}): "
        f"MAE={test_metrics_ens['mae']:.3f} g/dL | RMSE={test_metrics_ens['rmse']:.3f} | "
        f"r={test_metrics_ens['pearson_r']:.3f} | ROC-AUC={roc_auc:.3f} | "
        f"90% Conformal Coverage={test_coverage:.3f} (+/-{conformal_q90:.2f} g/dL)"
    )

    # Save artifacts
    feature_baselines = {col: round(float(np.nanmedian(X_norm[tr_full_idx, i])), 5) for i, col in enumerate(feat_cols)}
    joblib.dump(
        {
            "pipeline": final_tab,
            "feature_columns": feat_cols,
            "feature_baselines": feature_baselines,
        },
        ARTIFACT_DIR / "tabular_pipeline.joblib",
    )
    torch.save(final_cnn.state_dict(), ARTIFACT_DIR / "cnn_regressor.pt")

    # Feature importance & figures
    perm_res = permutation_importance(final_tab, X_norm[te_idx], y_te, n_repeats=12, random_state=42, scoring="neg_mean_absolute_error")
    imp_order = np.argsort(perm_res.importances_mean)[::-1][:15]
    top_perm = [
        {
            "feature": feat_cols[idx],
            "importance_mae_drop": round(float(perm_res.importances_mean[idx]), 4),
            "std": round(float(perm_res.importances_std[idx]), 4),
        }
        for idx in imp_order
    ]

    _plot_test_parity_and_bland_altman(y_te, test_ens_pred, conformal_q90, test_metrics_ens)
    _plot_roc_and_confusion(y_te_cls, test_ens_pred, fpr, tpr, roc_auc, pr_auc, prec_curve, rec_curve, pred_pos_110)
    _plot_conformal_calibration(y_te, test_ens_pred, conformal_q90, test_coverage)
    _plot_feature_importance(top_perm)
    _plot_cam_examples(rows, te_idx, test_ens_pred, final_cnn)

    seg_metrics = {}
    seg_json = ARTIFACT_DIR / "segmentation_metrics.json"
    if seg_json.exists():
        seg_metrics = json.loads(seg_json.read_text(encoding="utf-8"))

    metadata = {
        "version": "ocusense-v1.0.0",
        "project_name": "OcuSense (formerly HemoLens)",
        "color_normalization": "Shades-of-Gray (Minkowski p=6)",
        "who_guideline": "WHO 2024 Haemoglobin Cutoffs",
        "abstain_max_interval_g_dl": 4.0,
        "ensemble": {
            "w_tab": round(best_w, 3),
            "w_cnn": round(1.0 - best_w, 3),
            "cnn_input_size": CNN_SIZE,
            "unet_input_size": 160,
        },
        "conformal": {
            "target_confidence": 0.90,
            "q90_half_width": conformal_q90,
            "calibration_n": n_cal,
            "locked_test_empirical_coverage": round(test_coverage, 4),
        },
        "dataset": {
            "hb_dataset": "CP-AnemiC (dawahealth/anaemia-conjunctival)",
            "seg_dataset": "Anemia-seg (bharath56858/Anemia-seg, Apache-2.0)",
            "total_hb_samples": len(rows),
            "train_cv_samples": int(len(tr_full_idx)),
            "locked_test_samples": int(len(te_idx)),
            "hb_range_g_dl": [round(float(y_all.min()), 2), round(float(y_all.max()), 2)],
        },
        "cv_benchmark": cv_benchmark,
        "ablations": {
            "normalization": abl_norm,
            "feature_groups": abl_features,
            "cross_region_loro": cross_region,
        },
        "locked_test_metrics": {
            "tabular_hgb": test_metrics_tab,
            "cnn_regressor": test_metrics_cnn,
            "hybrid_ensemble": test_metrics_ens,
            "anemia_screening": {
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "sensitivity_at_11_g_dl": round(sens_110, 4),
                "specificity_at_11_g_dl": round(spec_110, 4),
                "optimal_youden_hb_cutoff": round(opt_hb_cutoff, 2),
                "sensitivity_at_youden": round(sens_y, 4),
                "specificity_at_youden": round(spec_y, 4),
            },
        },
        "segmentation_metrics": seg_metrics,
        "top_permutation_features": top_perm,
        "feature_columns": feat_cols,
        "feature_baselines": feature_baselines,
        "training_seconds_total": round(time.perf_counter() - t_start, 1),
    }

    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model bundle metadata and all 8 figures in {round(time.perf_counter() - t_start, 1)}s.")


def _plot_eda(y_all: np.ndarray, y_cls: np.ndarray, age_y: np.ndarray, lab_a: np.ndarray, rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)

    axes[0].hist(y_all[y_cls == 1], bins=18, alpha=0.72, color="#e11d48", label="Anemic")
    axes[0].hist(y_all[y_cls == 0], bins=18, alpha=0.72, color="#0284c7", label="Non-Anemic")
    axes[0].axvline(11.0, color="#0f172a", linestyle="--", linewidth=1.2, label="11.0 g/dL Ref")
    axes[0].set_title("CP-AnemiC Haemoglobin Distribution (n=710)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Lab Haemoglobin (g/dL)")
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)

    r_corr = float(np.corrcoef(lab_a, y_all)[0, 1])
    axes[1].scatter(lab_a, y_all, c=y_cls, cmap="coolwarm", alpha=0.55, s=16)
    m, b = np.polyfit(lab_a, y_all, 1)
    xs = np.linspace(lab_a.min(), lab_a.max(), 100)
    axes[1].plot(xs, m * xs + b, color="#0f172a", linewidth=1.5, label=f"r = {r_corr:.3f}")
    axes[1].set_title("Conjunctiva Redness (CIELAB a*) vs Lab Hb", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Normalized Mean CIELAB a*")
    axes[1].set_ylabel("Lab Haemoglobin (g/dL)")
    axes[1].legend(fontsize=8)

    reg_counts: dict[str, int] = {}
    for r in rows:
        key = r["region"] or "Unknown"
        reg_counts[key] = reg_counts.get(key, 0) + 1
    top_regs = sorted(reg_counts.items(), key=lambda x: x[1], reverse=True)[:6]
    axes[2].barh([k for k, _ in reversed(top_regs)], [v for _, v in reversed(top_regs)], color="#0d9488")
    axes[2].set_title("Top Clinical Collection Regions", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Patient Count")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_hb_distribution.png", bbox_inches="tight")
    plt.close(fig)


def _plot_cv_benchmark(cv_bench: dict[str, dict]) -> None:
    ordered = sorted(cv_bench.items(), key=lambda kv: kv[1]["mae"], reverse=True)
    names = [k for k, _ in ordered]
    maes = [v["mae"] for _, v in ordered]
    rmses = [v["rmse"] for _, v in ordered]

    y_pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    h = 0.36
    bars1 = ax.barh(y_pos - h / 2, maes, height=h, color="#0284c7", label="MAE (g/dL)")
    bars2 = ax.barh(y_pos + h / 2, rmses, height=h, color="#64748b", label="RMSE (g/dL)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("5-Fold Stratified CV Error (g/dL, Lower is Better)")
    ax.set_title("OcuSense 5-Fold Cross-Validation Model Benchmark (CP-AnemiC Train Split)", fontsize=11, fontweight="bold")
    ax.legend()
    for b in bars1:
        ax.text(b.get_width() + 0.02, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_benchmark_cv.png", bbox_inches="tight")
    plt.close(fig)


def _plot_ablations(abl_norm: dict, abl_feat: dict, cross_reg: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)

    k1 = ["Raw RGB\n(No WB)", "Shades-of-Gray\n(p=6)"]
    v1 = [abl_norm["raw_rgb_no_wb"]["mae"], abl_norm["shades_of_gray_p6"]["mae"]]
    axes[0].bar(k1, v1, color=["#94a3b8", "#0284c7"], width=0.5)
    axes[0].set_ylabel("5-Fold CV MAE (g/dL)")
    axes[0].set_title("Illumination Normalization Ablation", fontsize=10, fontweight="bold")
    for i, val in enumerate(v1):
        axes[0].text(i, val + 0.02, f"{val:.3f}", ha="center", fontsize=9)

    k2 = ["Color & Pallor", "+ Texture", "+ Demographics"]
    v2 = [
        abl_feat["color_pallor_only"]["mae"],
        abl_feat["color_plus_texture"]["mae"],
        abl_feat["full_multimodal_features"]["mae"],
    ]
    axes[1].bar(k2, v2, color=["#64748b", "#0ea5e9", "#0f766e"], width=0.55)
    axes[1].set_title("Feature Group Ablation (5-Fold CV MAE)", fontsize=10, fontweight="bold")
    for i, val in enumerate(v2):
        axes[1].text(i, val + 0.02, f"{val:.3f}", ha="center", fontsize=9)

    r_names = list(cross_reg.keys())
    r_maes = [cross_reg[k]["mae"] for k in r_names]
    axes[2].bar(r_names, r_maes, color="#f59e0b", width=0.55)
    axes[2].set_title("Cross-Region LORO Generalisation MAE", fontsize=10, fontweight="bold")
    axes[2].tick_params(axis="x", rotation=22)
    for i, val in enumerate(r_maes):
        axes[2].text(i, val + 0.02, f"{val:.3f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ablation_studies.png", bbox_inches="tight")
    plt.close(fig)


def _plot_test_parity_and_bland_altman(y_te: np.ndarray, y_pred: np.ndarray, q90: float, metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), dpi=150)

    axes[0].errorbar(y_te, y_pred, yerr=q90, fmt="o", alpha=0.65, color="#0284c7", ecolor="#bae6fd", capsize=2, markersize=5)
    lims = [min(y_te.min(), y_pred.min()) - 0.5, max(y_te.max(), y_pred.max()) + 0.5]
    axes[0].plot(lims, lims, "k--", linewidth=1.3, label="Identity (y = x)")
    axes[0].fill_between(lims, [l - 1.0 for l in lims], [l + 1.0 for l in lims], color="#e2e8f0", alpha=0.45, label="+/- 1.0 g/dL Band")
    axes[0].set_title(
        f"Locked Test Parity Plot (n={len(y_te)})\nMAE={metrics['mae']:.2f} g/dL, r={metrics['pearson_r']:.2f}",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].set_xlabel("Reference Laboratory Hb (g/dL)")
    axes[0].set_ylabel("OcuSense Predicted Hb +/- 90% CI (g/dL)")
    axes[0].legend(fontsize=8)

    mean_vals = 0.5 * (y_te + y_pred)
    diff_vals = y_pred - y_te
    bias = float(np.mean(diff_vals))
    sd = float(np.std(diff_vals))
    axes[1].scatter(mean_vals, diff_vals, color="#0f766e", alpha=0.65, s=22)
    axes[1].axhline(bias, color="#0f172a", linestyle="-", linewidth=1.2, label=f"Mean Bias: {bias:+.2f} g/dL")
    axes[1].axhline(bias + 1.96 * sd, color="#e11d48", linestyle="--", linewidth=1.1, label=f"+1.96 SD: {bias + 1.96 * sd:+.2f}")
    axes[1].axhline(bias - 1.96 * sd, color="#e11d48", linestyle="--", linewidth=1.1, label=f"-1.96 SD: {bias - 1.96 * sd:+.2f}")
    axes[1].set_title("Bland-Altman Agreement Plot (Locked Test)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Mean of Predicted & Reference Hb (g/dL)")
    axes[1].set_ylabel("Predicted - Reference Hb (g/dL)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "test_parity_and_residuals.png", bbox_inches="tight")
    plt.close(fig)


def _plot_roc_and_confusion(
    y_cls: np.ndarray,
    y_pred: np.ndarray,
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    pr_auc: float,
    prec: np.ndarray,
    rec: np.ndarray,
    pred_bin: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=150)

    axes[0].plot(fpr, tpr, color="#0284c7", linewidth=2.0, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.0)
    axes[0].set_title("Anaemia Screening ROC Curve (Test)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].legend(fontsize=9)

    axes[1].plot(rec, prec, color="#0d9488", linewidth=2.0, label=f"PR-AUC = {pr_auc:.3f}")
    axes[1].set_title("Precision-Recall Curve (Test)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].legend(fontsize=9)

    cm = confusion_matrix(y_cls, pred_bin)
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Non-Anemic", "Anemic"])
    axes[2].set_yticklabels(["Non-Anemic", "Anemic"])
    axes[2].set_xlabel("Predicted (Hb < 11.0 g/dL)")
    axes[2].set_ylabel("Clinical Ground Truth")
    axes[2].set_title("Confusion Matrix (Test Set)", fontsize=10, fontweight="bold")
    for r_i in range(2):
        for c_i in range(2):
            axes[2].text(c_i, r_i, str(cm[r_i, c_i]), ha="center", va="center", fontsize=12, fontweight="bold", color="#0f172a")
    fig.colorbar(im, ax=axes[2], fraction=0.046)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clinical_roc_confusion.png", bbox_inches="tight")
    plt.close(fig)


def _plot_conformal_calibration(y_te: np.ndarray, y_pred: np.ndarray, q90: float, emp_cov: float) -> None:
    order = np.argsort(y_te)
    y_s = y_te[order]
    p_s = y_pred[order]
    inside = (y_s >= p_s - q90) & (y_s <= p_s + q90)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=150)
    xs = np.arange(len(y_s))
    axes[0].fill_between(xs, p_s - q90, p_s + q90, color="#bae6fd", alpha=0.6, label=f"90% Conformal Band (+/- {q90:.2f} g/dL)")
    axes[0].scatter(xs[inside], y_s[inside], color="#059669", s=16, label="Covered Ground Truth")
    axes[0].scatter(xs[~inside], y_s[~inside], color="#e11d48", s=24, marker="x", label="Outside Interval")
    axes[0].set_title(f"Conformal Coverage on Locked Test: {emp_cov * 100:.1f}% (Target 90%)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Locked Test Samples (Sorted by Reference Hb)")
    axes[0].set_ylabel("Haemoglobin (g/dL)")
    axes[0].legend(fontsize=8)

    # Error distribution histogram
    errs = np.abs(y_te - y_pred)
    axes[1].hist(errs, bins=18, color="#0284c7", alpha=0.8)
    axes[1].axvline(q90, color="#e11d48", linestyle="--", linewidth=1.6, label=f"90% Quantile (q90 = {q90:.2f} g/dL)")
    axes[1].axvline(float(np.mean(errs)), color="#0f172a", linestyle="-", linewidth=1.4, label=f"Test MAE = {np.mean(errs):.2f} g/dL")
    axes[1].set_title("Absolute Error Distribution vs Conformal q90", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("|Predicted Hb - Lab Hb| (g/dL)")
    axes[1].set_ylabel("Count")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_and_conformal.png", bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(top_perm: list[dict]) -> None:
    rev = list(reversed(top_perm))
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    ax.barh([x["feature"] for x in rev], [x["importance_mae_drop"] for x in rev], xerr=[x["std"] for x in rev], color="#0d9488", alpha=0.85)
    ax.set_xlabel("Permutation MAE Increase (g/dL, Higher = More Important)")
    ax.set_title("Top-15 Biomarker Permutation Importance on Locked Test Set", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance_shap.png", bbox_inches="tight")
    plt.close(fig)


def _plot_cam_examples(rows: list[dict], te_idx: np.ndarray, test_ens_pred: np.ndarray, cnn_model: ConjunctivaCNNRegressor) -> None:
    anemic_ex = None
    normal_ex = None
    for pos, idx in enumerate(te_idx):
        r = rows[idx]
        if anemic_ex is None and int(r["anemic_clinical"]) == 1 and float(r["hb"]) < 9.8:
            anemic_ex = (r, float(test_ens_pred[pos]))
        if normal_ex is None and int(r["anemic_clinical"]) == 0 and float(r["hb"]) >= 12.0:
            normal_ex = (r, float(test_ens_pred[pos]))
        if anemic_ex and normal_ex:
            break

    examples = [e for e in (anemic_ex, normal_ex) if e is not None]
    fig, axes = plt.subplots(len(examples), 3, figsize=(11, 3.3 * len(examples)), dpi=150)
    if len(examples) == 1:
        axes = np.array([axes])

    w_head = cnn_model.head.weight.detach().numpy().reshape(-1)
    for r_i, (row, pred_hb) in enumerate(examples):
        raw_rgb, _norm_rgb, mask, cnn_img = load_cp_sample(row)
        x_t = torch.from_numpy(cnn_img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            _out, fmap = cnn_model.forward_with_cam(x_t)
        fmap_np = fmap.squeeze(0).numpy()  # (C, H', W')
        cam_raw = np.tensordot(np.abs(w_head), fmap_np, axes=(0, 0))
        cam_resized = cv2.resize(cam_raw.astype(np.float32), (raw_rgb.shape[1], raw_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)

        roi_pil, cam_pil = generate_cam_overlay(raw_rgb, mask, cam_map=cam_resized)
        axes[r_i, 0].imshow(raw_rgb)
        axes[r_i, 0].set_title(f"{row['sample_id']} (Lab Hb: {row['hb']} g/dL)", fontsize=9, fontweight="bold")
        axes[r_i, 1].imshow(roi_pil)
        axes[r_i, 1].set_title("Isolated Conjunctiva ROI", fontsize=9, fontweight="bold")
        axes[r_i, 2].imshow(cam_pil)
        axes[r_i, 2].set_title(f"CNN CAM Saliency (Pred: {pred_hb:.1f} g/dL)", fontsize=9, fontweight="bold")
        for c_i in range(3):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cam_explainability_examples.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
