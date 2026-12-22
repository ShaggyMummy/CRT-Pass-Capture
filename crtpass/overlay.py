"""Compose the live camera preview with the projected CRT reference pattern."""
from __future__ import annotations

import cv2
import numpy as np

from .aspect import letterbox_rgb
from .scopes import as_luma, downscale


def _to_u8_rgb(luma: np.ndarray) -> np.ndarray:
    g = np.clip(as_luma(luma) * 255.0, 0, 255).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


def match_pattern(camera: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Resize the CRT pattern to the camera preview size."""
    cam = as_luma(camera)
    pat = as_luma(pattern)
    if pat.shape != cam.shape:
        pat = cv2.resize(pat, (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_AREA)
    return pat


def camera_is_live(camera: np.ndarray, min_mean: float = 1e-4) -> bool:
    """True when the preview buffer actually contains a camera frame."""
    if camera is None:
        return False
    luma = as_luma(camera)
    return bool(luma.size) and float(np.max(luma)) > min_mean


def preview_overlay(camera: np.ndarray, pattern: np.ndarray, width: int, height: int,
                    opacity: float = 0.45, invert_diff: bool = False) -> np.ndarray:
    """Build the 4:3 DSI overlay from the live camera and the CRT pattern.

    Both feeds are resampled to the same ``width×height`` 4:3 preview so the
    camera image stays visible under the pattern guide. A blank camera buffer
    falls back to the pattern alone rather than a black pane.
    """
    w, h = int(width), int(height)
    pat = cv2.resize(as_luma(pattern), (w, h), interpolation=cv2.INTER_AREA)
    if not camera_is_live(camera):
        return blend_overlay(pat, pat, opacity=1.0, invert_diff=False)
    cam = cv2.resize(as_luma(camera), (w, h), interpolation=cv2.INTER_AREA)
    return blend_overlay(cam, pat, opacity=opacity, invert_diff=invert_diff)


def blend_overlay(camera: np.ndarray, pattern: np.ndarray, opacity: float = 0.45,
                  invert_diff: bool = False) -> np.ndarray:
    """Return an RGB uint8 preview.

    opacity: 0 = camera only, 1 = pattern only.
    invert_diff: show |camera − pattern| (alignment error) instead of a blend.
    """
    cam = as_luma(camera)
    pat = match_pattern(cam, pattern)
    if invert_diff:
        diff = np.abs(cam - pat)
        # boost the residual so small misalignment is visible
        vis = np.clip(diff * 2.5, 0.0, 1.0)
        rgb = np.zeros(cam.shape + (3,), dtype=np.uint8)
        v = (vis * 255).astype(np.uint8)
        rgb[..., 0] = v
        rgb[..., 1] = (v * 0.4).astype(np.uint8)
        rgb[..., 2] = 40
        return rgb
    a = float(np.clip(opacity, 0.0, 1.0))
    mix = (1.0 - a) * cam + a * pat
    rgb = _to_u8_rgb(mix)
    # tint the pattern contribution slightly green so the overlay reads as a guide
    if a > 0:
        guide = (pat * a * 80).astype(np.uint8)
        rgb[..., 1] = np.clip(rgb[..., 1].astype(np.int16) + guide, 0, 255).astype(np.uint8)
    return rgb


def focus_loupe(camera: np.ndarray, center: tuple[int, int] | None = None,
                crop: int = 48, scale: int = 3) -> np.ndarray:
    """Nearest-neighbour zoom of a square crop, returned as RGB uint8."""
    luma = as_luma(camera)
    h, w = luma.shape
    cx, cy = center if center is not None else (w // 2, h // 2)
    half = max(8, int(crop) // 2)
    x0 = int(np.clip(cx - half, 0, max(0, w - 2 * half)))
    y0 = int(np.clip(cy - half, 0, max(0, h - 2 * half)))
    patch = luma[y0:y0 + 2 * half, x0:x0 + 2 * half]
    if patch.size == 0:
        patch = luma
    zh, zw = patch.shape[0] * int(scale), patch.shape[1] * int(scale)
    zoom = cv2.resize(patch, (zw, zh), interpolation=cv2.INTER_NEAREST)
    rgb = _to_u8_rgb(zoom)
    # crosshair
    rgb[zh // 2, :] = (220, 80, 70)
    rgb[:, zw // 2] = (220, 80, 70)
    return rgb


def side_by_side(left: np.ndarray, right: np.ndarray, width: int, height: int,
                 gap: int = 6) -> np.ndarray:
    """Place two luma/RGB images into one RGB canvas of the given size."""
    width, height = int(width), int(height)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (12, 14, 16)
    half = (width - gap) // 2
    for i, src in enumerate((left, right)):
        if src is None:
            continue
        if src.ndim == 2 or (src.ndim == 3 and src.shape[2] == 1):
            rgb = _to_u8_rgb(src)
        else:
            rgb = src
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb * (255.0 if float(np.max(rgb)) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        fitted = letterbox_rgb(rgb, half, height)
        x0 = 0 if i == 0 else half + gap
        canvas[:, x0:x0 + half] = fitted
    return canvas


def preview_pair(camera: np.ndarray, pattern: np.ndarray, width: int, height: int,
                 opacity: float, invert_diff: bool) -> np.ndarray:
    """Downscale both feeds and return the overlay used on the Align tab."""
    cam = downscale(camera, width, height)
    pat = downscale(pattern, width, height)
    return blend_overlay(cam, pat, opacity=opacity, invert_diff=invert_diff)
