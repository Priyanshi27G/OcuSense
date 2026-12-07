"""Compact PyTorch CNN regressor with GAP -> Linear head for exact CAM generation."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConjunctivaCNNRegressor(nn.Module):
    """Lightweight CNN with Global Average Pooling -> Linear head (exact CAM = Grad-CAM)."""

    def __init__(self, in_channels: int = 3, base_ch: int = 16) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(base_ch * 4, 1)

    def forward_with_cam(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (predicted_hb [B,1], last_conv_feature_map [B,C,H',W'])."""
        fmap = self.features(x)
        pooled = self.pool(fmap).flatten(1)
        out = self.head(self.dropout(pooled))
        return out, fmap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_cam(x)
        return out
