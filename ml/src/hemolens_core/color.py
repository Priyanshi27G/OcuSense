"""Color space conversion and white-balance normalization utilities."""

from __future__ import annotations

import numpy as np


def rgb_to_lab(image_rgb: np.ndarray) -> np.ndarray:
    """Convert a uint8 RGB image (H, W, 3) to CIELAB float64 (L in [0,100], a/b centered at 0)."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected image shape (H, W, 3)")

    rgb = np.clip(image_rgb.astype(np.float64) / 255.0, 0.0, 1.0)
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    # sRGB to CIE XYZ (D65 illuminant)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    epsilon = (6.0 / 29.0) ** 3
    kappa_inv = 1.0 / (3.0 * (6.0 / 29.0) ** 2)
    offset = 4.0 / 29.0

    fx = np.where(x > epsilon, np.cbrt(x), x * kappa_inv + offset)
    fy = np.where(y > epsilon, np.cbrt(y), y * kappa_inv + offset)
    fz = np.where(z > epsilon, np.cbrt(z), z * kappa_inv + offset)

    l_chan = 116.0 * fy - 16.0
    a_chan = 500.0 * (fx - fy)
    b_chan = 200.0 * (fy - fz)
    return np.stack([l_chan, a_chan, b_chan], axis=-1)


def normalize_shades_of_gray(image_rgb: np.ndarray, p: int = 6) -> np.ndarray:
    """Apply Minkowski p-norm Shades-of-Gray white balance normalization."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected image shape (H, W, 3)")
    if p < 1:
        raise ValueError("Minkowski norm order p must be >= 1")

    img = image_rgb.astype(np.float64)
    # Minkowski p-norm per channel
    illum = np.mean(np.power(np.maximum(img, 1e-6), p), axis=(0, 1)) ** (1.0 / p)
    illum = np.maximum(illum, 1e-6)
    scale = np.mean(illum) / illum
    balanced = np.clip(img * scale[None, None, :], 0.0, 255.0)
    return balanced.astype(np.uint8)
