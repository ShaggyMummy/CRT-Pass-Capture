"""Turn rectified captures into aligned pass images and an RGB composite."""
from __future__ import annotations

import cv2
import numpy as np

from .layout import Layout


def extract_content(rectified: np.ndarray, layout: Layout, src_w: int, src_h: int) -> np.ndarray:
    """Crop the letterboxed content area and resize to the source resolution."""
    x, y, w, h = layout.fit_content(src_w, src_h)
    crop = rectified[y:y + h, x:x + w]
    interp = cv2.INTER_AREA if (w >= src_w and h >= src_h) else cv2.INTER_CUBIC
    out = cv2.resize(crop, (src_w, src_h), interpolation=interp)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def combine_rgb(passes: dict[str, np.ndarray]) -> np.ndarray:
    """Stack R, G, B pass images into an HxWx3 float32 image."""
    missing = [p for p in "RGB" if p not in passes]
    if missing:
        raise ValueError(f"cannot build RGB composite, missing passes {missing}")
    return np.stack([passes["R"], passes["G"], passes["B"]], axis=-1).astype(np.float32)


def to_uint16(img: np.ndarray) -> np.ndarray:
    return np.round(np.clip(img, 0.0, 1.0) * 65535.0).astype("<u2")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
