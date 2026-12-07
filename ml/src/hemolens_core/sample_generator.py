"""Deterministic synthetic conjunctiva image generator for prototype demos and testing."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_synthetic_eye_image(preset: str = "healthy") -> Image.Image:
    """Generate a 480x360 synthetic lower-eyelid eye image for a given demo preset.

    Supported presets: 'healthy', 'mild_anemia', 'severe_anemia', 'blurry_bad'.
    """
    w, h = 480, 360
    presets = {
        "healthy": {
            "skin": (196, 152, 126),
            "sclera": (236, 236, 234),
            "conjunctiva": (208, 122, 118),
            "vessel": (175, 58, 66),
            "blur": False,
        },
        "mild_anemia": {
            "skin": (196, 156, 132),
            "sclera": (236, 236, 234),
            "conjunctiva": (196, 146, 140),
            "vessel": (176, 108, 108),
            "blur": False,
        },
        "severe_anemia": {
            "skin": (194, 158, 136),
            "sclera": (235, 235, 233),
            "conjunctiva": (184, 174, 170),
            "vessel": (170, 150, 148),
            "blur": False,
        },
        "blurry_bad": {
            "skin": (36, 28, 25),
            "sclera": (58, 56, 54),
            "conjunctiva": (48, 36, 36),
            "vessel": (44, 34, 34),
            "blur": True,
        },
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(presets)}")

    cfg = presets[preset]
    rng = np.random.default_rng(seed=42)

    img = Image.new("RGB", (w, h), cfg["skin"])
    draw = ImageDraw.Draw(img)

    # Sclera almond shape in upper-middle half
    draw.ellipse([72, 42, 408, 210], fill=cfg["sclera"], outline=(150, 120, 105), width=2)
    # Iris and pupil
    draw.ellipse([186, 62, 294, 170], fill=(74, 52, 38), outline=(45, 30, 22), width=2)
    draw.ellipse([218, 94, 262, 138], fill=(18, 16, 16))
    draw.ellipse([248, 98, 257, 107], fill=(225, 225, 225))  # small glint

    # Pulled-down lower palpebral conjunctiva crescent/ellipse
    draw.chord([84, 156, 396, 294], start=0, end=180, fill=cfg["conjunctiva"])
    draw.ellipse([108, 182, 372, 274], fill=cfg["conjunctiva"])

    # Lower lid margin highlight and subtle microvascular capillaries for realistic texture
    for idx in range(18):
        x_start = 122 + idx * 13
        y_start = 192 + (idx % 3) * 6
        x_mid = x_start + int((idx % 2 - 0.5) * 14)
        y_mid = y_start + 24 + (idx % 4) * 5
        x_end = x_mid + int(((idx + 1) % 3 - 1) * 10)
        y_end = min(268, y_mid + 22)
        draw.line([(x_start, y_start), (x_mid, y_mid), (x_end, y_end)], fill=cfg["vessel"], width=2)

    # Lower skin fold shadow line
    draw.arc([84, 210, 396, 304], start=12, end=168, fill=(142, 102, 84), width=3)

    arr = np.array(img, dtype=np.int16)
    # Deterministic skin/mucosa micro-texture so Laplacian variance reflects real sharpness
    noise_amp = 4 if cfg["blur"] else 9
    texture = rng.integers(-noise_amp, noise_amp + 1, size=(h, w, 1), dtype=np.int16)
    arr = np.clip(arr + texture, 0, 255).astype(np.uint8)
    result = Image.fromarray(arr, mode="RGB")

    if cfg["blur"]:
        result = result.filter(ImageFilter.BoxBlur(radius=9))

    result.info["synthetic_preset"] = preset
    return result
