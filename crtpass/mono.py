"""Selectable monochrome conversion for live preview and capture.

Previously the stack was inconsistent:
  * Picamera2 stills / RGB arrays used an unweighted channel average
    ``arr[..., :3].mean(axis=2)`` (the AVG method below).
  * Picamera2 live preview used the YUV420 lores Y plane (close to LUMA).
  * V4L2 used OpenCV ``COLOR_BGR2GRAY`` (Rec.601 luma).
  * Overlay / scopes averaged channels again if a 3-channel buffer arrived.

The CAMERA tab now picks one method that is applied to both preview and capture.
"""
from __future__ import annotations

import numpy as np

MONO_METHODS = ("LUMA", "GREEN", "RED", "BLUE", "AVG")
# Rec.601 weights — matches NTSC / OpenCV BGR2GRAY and the ISP Y plane.
LUMA_WEIGHTS = (0.299, 0.587, 0.114)


def normalize_method(method: str | None) -> str:
    name = str(method or "LUMA").strip().upper()
    return name if name in MONO_METHODS else "LUMA"


def to_mono(image: np.ndarray, method: str = "LUMA") -> np.ndarray:
    """Convert a camera array to float32 grayscale in [0, 1]."""
    a = np.asarray(image)
    method = normalize_method(method)
    if a.ndim == 2:
        g = a.astype(np.float32)
    elif a.ndim == 3:
        rgb = a[..., :3].astype(np.float32)
        if method == "RED":
            g = rgb[..., 0]
        elif method == "GREEN":
            g = rgb[..., 1]
        elif method == "BLUE":
            g = rgb[..., 2]
        elif method == "AVG":
            g = rgb.mean(axis=2)
        else:
            wr, wg, wb = LUMA_WEIGHTS
            g = wr * rgb[..., 0] + wg * rgb[..., 1] + wb * rgb[..., 2]
    else:
        raise ValueError(f"unexpected camera array shape {a.shape}")
    if g.size and float(np.max(g)) > 1.5:
        g = g / 255.0
    return np.clip(g, 0.0, 1.0).astype(np.float32)


def needs_color_preview(method: str) -> bool:
    """True when live preview cannot use the cheap Y plane alone."""
    return normalize_method(method) != "LUMA"
