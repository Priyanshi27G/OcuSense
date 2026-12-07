"""Train CompactUNet on Anemia-seg and compare against classical CIELAB Otsu baseline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "src"))

from hemolens_core.segmentation import segment_classical_opencv, segment_with_unet  # noqa: E402
from hemolens_core.unet_model import CompactUNet, rasterize_yolo_polygon  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "ml" / "data" / "anemia_seg_manifest.csv"
ARTIFACT_DIR = REPO_ROOT / "ml" / "artifacts" / "model_store" / "ocusense-v1.0.0"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"

IMG_SIZE = 160


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ConjunctivaSegDataset(Dataset):
    """Dataset of full-eye images and rasterized conjunctiva masks."""

    def __init__(self, rows: list[dict], augment: bool = False) -> None:
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.augment = augment
        for row in rows:
            img_path = REPO_ROOT / row["image_path"]
            lbl_path = REPO_ROOT / row["label_path"]
            img = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
            mask = rasterize_yolo_polygon(lbl_path, img.shape[0], img.shape[1])
            img_res = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            mask_res = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
            self.samples.append((img_res, (mask_res > 0).astype(np.float32)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img, mask = self.samples[idx]
        img = img.copy()
        mask = mask.copy()

        if self.augment:
            if random.random() < 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
            # Mild brightness / contrast jitter mimicking field lighting
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-14.0, 14.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        y = torch.from_numpy(mask[None, ...].astype(np.float32))
        return x, y


def compute_mask_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Compute Dice, IoU, precision, and recall on binary boolean arrays."""
    p = pred.astype(bool)
    t = target.astype(bool)
    tp = float(np.sum(p & t))
    fp = float(np.sum(p & ~t))
    fn = float(np.sum(~p & t))
    dice = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    iou = tp / max(1.0, tp + fp + fn)
    prec = tp / max(1.0, tp + fp)
    rec = tp / max(1.0, tp + fn)
    return {"dice": dice, "iou": iou, "precision": prec, "recall": rec}


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + 1e-6
    dice_loss = 1.0 - ((2.0 * inter + 1e-6) / denom).mean()
    return 0.5 * bce + 0.5 * dice_loss


def main() -> None:
    set_seed(42)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with MANIFEST_PATH.open("r", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] == "val"]
    test_rows = [r for r in all_rows if r["split"] == "test"]
    print(f"Loaded Anemia-seg manifest: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")

    train_ds = ConjunctivaSegDataset(train_rows, augment=True)
    val_ds = ConjunctivaSegDataset(val_rows, augment=False)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    model = CompactUNet(in_channels=3, out_channels=1, base_ch=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=28)

    best_val_dice = -1.0
    best_state = None
    history: list[dict] = []

    t0 = time.perf_counter()
    epochs = 28
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for x, y in train_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = bce_dice_loss(logits, y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        val_dices: list[float] = []
        val_ious: list[float] = []
        with torch.no_grad():
            for x, y in val_loader:
                probs = torch.sigmoid(model(x)).numpy()
                trues = y.numpy()
                for i in range(probs.shape[0]):
                    m = compute_mask_metrics(probs[i, 0] >= 0.45, trues[i, 0] > 0.5)
                    val_dices.append(m["dice"])
                    val_ious.append(m["iou"])

        mean_val_dice = float(np.mean(val_dices))
        mean_val_iou = float(np.mean(val_ious))
        mean_loss = float(np.mean(train_losses))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(mean_loss, 4),
                "val_dice": round(mean_val_dice, 4),
                "val_iou": round(mean_val_iou, 4),
            }
        )
        if mean_val_dice > best_val_dice:
            best_val_dice = mean_val_dice
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch in {1, 5, 10, 15, 20, 28}:
            print(f"Epoch {epoch:02d}/{epochs} | loss={mean_loss:.4f} | val_dice={mean_val_dice:.4f} | val_iou={mean_val_iou:.4f}")

    train_secs = round(time.perf_counter() - t0, 1)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    unet_path = ARTIFACT_DIR / "unet_segmenter.pt"
    torch.save(model.state_dict(), unet_path)
    print(f"Saved best CompactUNet (val_dice={best_val_dice:.4f}) to {unet_path} in {train_secs}s")

    # Held-out test evaluation comparing Classical OpenCV vs CompactUNet at native resolution
    classical_scores: list[dict[str, float]] = []
    unet_scores: list[dict[str, float]] = []
    unet_times_ms: list[float] = []
    vis_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = []

    for row in test_rows:
        img_rgb = np.array(Image.open(REPO_ROOT / row["image_path"]).convert("RGB"), dtype=np.uint8)
        gt_mask = rasterize_yolo_polygon(REPO_ROOT / row["label_path"], img_rgb.shape[0], img_rgb.shape[1]) > 0

        res_cv = segment_classical_opencv(img_rgb)
        t_s = time.perf_counter()
        res_unet = segment_with_unet(img_rgb, model, input_size=IMG_SIZE)
        unet_times_ms.append((time.perf_counter() - t_s) * 1000.0)

        m_cv = compute_mask_metrics(res_cv.mask, gt_mask)
        m_un = compute_mask_metrics(res_unet.mask, gt_mask)
        classical_scores.append(m_cv)
        unet_scores.append(m_un)
        vis_records.append((img_rgb, gt_mask, res_cv.mask, res_unet.mask, m_cv["dice"], m_un["dice"]))

    def summarize(scores: list[dict[str, float]]) -> dict[str, float]:
        return {
            "dice_mean": round(float(np.mean([s["dice"] for s in scores])), 4),
            "dice_std": round(float(np.std([s["dice"] for s in scores])), 4),
            "iou_mean": round(float(np.mean([s["iou"] for s in scores])), 4),
            "precision_mean": round(float(np.mean([s["precision"] for s in scores])), 4),
            "recall_mean": round(float(np.mean([s["recall"] for s in scores])), 4),
        }

    metrics = {
        "dataset": "Anemia-seg (full-eye polygon masks, patient/augmentation-group isolated)",
        "splits": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)},
        "train_seconds_cpu": train_secs,
        "best_val_dice": round(best_val_dice, 4),
        "unet_test_latency_ms": round(float(np.mean(unet_times_ms)), 2),
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "classical_opencv_test": summarize(classical_scores),
        "compact_unet_test": summarize(unet_scores),
        "history": history,
    }

    metrics_path = ARTIFACT_DIR / "segmentation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Segmentation Test Comparison:")
    print(f"  Classical OpenCV Otsu -> Dice={metrics['classical_opencv_test']['dice_mean']:.4f}, IoU={metrics['classical_opencv_test']['iou_mean']:.4f}")
    print(f"  CompactUNet (CPU)     -> Dice={metrics['compact_unet_test']['dice_mean']:.4f}, IoU={metrics['compact_unet_test']['iou_mean']:.4f}")

    # Plot segmentation visual comparison & metric bar chart
    vis_sorted = sorted(vis_records, key=lambda x: x[5], reverse=True)
    chosen = [vis_sorted[0], vis_sorted[len(vis_sorted) // 2], vis_sorted[-2 if len(vis_sorted) > 2 else -1]]

    fig = plt.figure(figsize=(13, 9), dpi=160)
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 1], height_ratios=[1, 1, 1], hspace=0.28, wspace=0.14)
    col_titles = ["Original Full-Eye Photo", "Ground Truth Polygon", "Classical OpenCV Otsu", "Trained CompactUNet"]
    for row_i, (img, gt, cv_m, un_m, d_cv, d_un) in enumerate(chosen):
        panels = [
            (img, ""),
            (_overlay_mask(img, gt, (16, 185, 129)), "GT Mask"),
            (_overlay_mask(img, cv_m, (245, 158, 11)), f"Dice={d_cv:.3f}"),
            (_overlay_mask(img, un_m, (14, 165, 233)), f"Dice={d_un:.3f}"),
        ]
        for col_i, (panel_img, sub) in enumerate(panels):
            ax = fig.add_subplot(gs[row_i, col_i])
            ax.imshow(panel_img)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(col_titles[col_i], fontsize=10, fontweight="bold")
            if sub:
                ax.set_xlabel(sub, fontsize=9, fontweight="bold")

    fig.suptitle(
        f"Conjunctiva Segmentation Held-Out Test (n={len(test_rows)}): "
        f"Classical Dice={metrics['classical_opencv_test']['dice_mean']:.3f} vs "
        f"CompactUNet Dice={metrics['compact_unet_test']['dice_mean']:.3f}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig_path = FIGURES_DIR / "segmentation_comparison.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path}")


def _overlay_mask(img: np.ndarray, mask: np.ndarray, rgb: tuple[int, int, int]) -> np.ndarray:
    out = img.copy().astype(np.float32)
    m = mask.astype(bool)
    color = np.array(rgb, dtype=np.float32)
    out[m] = 0.50 * out[m] + 0.50 * color
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    cv2.drawContours(out_u8, contours, -1, rgb, thickness=2)
    return out_u8


if __name__ == "__main__":
    main()
