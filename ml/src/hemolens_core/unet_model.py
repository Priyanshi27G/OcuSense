"""Compact PyTorch U-Net for lower palpebral conjunctiva segmentation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CompactUNet(nn.Module):
    """Lightweight 4-stage encoder-decoder U-Net (~480K params) for CPU-friendly segmentation."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_ch: int = 16) -> None:
        super().__init__()
        self.enc1 = _DoubleConv(in_channels, base_ch)
        self.enc2 = _DoubleConv(base_ch, base_ch * 2)
        self.enc3 = _DoubleConv(base_ch * 2, base_ch * 4)
        self.enc4 = _DoubleConv(base_ch * 4, base_ch * 8)

        self.bottleneck = _DoubleConv(base_ch * 8, base_ch * 16)

        self.up4 = nn.Conv2d(base_ch * 16, base_ch * 8, kernel_size=1)
        self.dec4 = _DoubleConv(base_ch * 16, base_ch * 8)

        self.up3 = nn.Conv2d(base_ch * 8, base_ch * 4, kernel_size=1)
        self.dec3 = _DoubleConv(base_ch * 8, base_ch * 4)

        self.up2 = nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=1)
        self.dec2 = _DoubleConv(base_ch * 4, base_ch * 2)

        self.up1 = nn.Conv2d(base_ch * 2, base_ch, kernel_size=1)
        self.dec1 = _DoubleConv(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        b = self.bottleneck(F.max_pool2d(e4, 2))

        d4 = self.up4(F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False))
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False))
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False))
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False))
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)


def rasterize_yolo_polygon(label_path: str | Path, height: int, width: int) -> np.ndarray:
    """Rasterize normalized YOLO polygon annotation file into a binary uint8 mask (0/1)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    lines = Path(label_path).read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        pts = np.zeros_like(coords, dtype=np.int32)
        pts[:, 0] = np.clip(np.round(coords[:, 0] * width), 0, width - 1)
        pts[:, 1] = np.clip(np.round(coords[:, 1] * height), 0, height - 1)
        cv2.fillPoly(mask, [pts], 1)
    return mask
