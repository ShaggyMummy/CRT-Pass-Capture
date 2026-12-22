"""NTSC 4:3 display-aspect helpers.

``720×480`` and ``720×240`` composite frames use non-square pixels. Shown on a
4:3 CRT the pixel aspect is ``(4/3) / (width/height)`` — 8:9 for 480-line and
4:9 for 240-line. Geometry that must look square on the tube is drawn in a
square-pixel 4:3 canvas and then scaled to the framebuffer. UI preview panes
letterbox that framebuffer into a 4:3 viewport so the DSI panel matches the CRT.
"""
from __future__ import annotations

import cv2
import numpy as np

DAR = 4.0 / 3.0


def pixel_aspect(width: int, height: int, dar: float = DAR) -> float:
    """Pixel aspect ratio (pixel width / pixel height) for a 4:3 display."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return float(dar) / (float(width) / float(height))


def square_pixel_size(width: int, height: int, dar: float = DAR) -> tuple[int, int]:
    """Square-pixel canvas with the same 4:3 DAR as the framebuffer."""
    return int(round(height * dar)), int(height)


def needs_dar_correction(width: int, height: int, dar: float = DAR, tol: float = 0.02) -> bool:
    """True when the framebuffer is not already square-pixel 4:3."""
    if height <= 0:
        return False
    return abs((width / height) - dar) > tol


def to_square_pixels(frame: np.ndarray, dar: float = DAR) -> np.ndarray:
    """Resample a framebuffer to square pixels at the same height."""
    h, w = frame.shape[:2]
    sw, sh = square_pixel_size(w, h, dar)
    if (w, h) == (sw, sh):
        return frame
    interp = cv2.INTER_AREA if sw < w else cv2.INTER_LINEAR
    return cv2.resize(frame, (sw, sh), interpolation=interp)


def to_framebuffer(square: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale a square-pixel 4:3 canvas onto the NTSC framebuffer."""
    if square.shape[0] == height and square.shape[1] == width:
        return square.astype(np.float32)
    interp = cv2.INTER_AREA if width < square.shape[1] else cv2.INTER_LINEAR
    out = cv2.resize(square.astype(np.float32), (int(width), int(height)), interpolation=interp)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def fit_dar_rect(box: tuple[int, int, int, int], dar: float = DAR) -> tuple[int, int, int, int]:
    """Largest ``dar`` rectangle centered in ``box`` (x, y, w, h)."""
    x, y, w, h = (int(v) for v in box)
    if w <= 0 or h <= 0:
        return (x, y, max(w, 0), max(h, 0))
    if w / h > dar:
        nw, nh = int(round(h * dar)), h
    else:
        nw, nh = w, int(round(w / dar))
    nw = max(1, min(w, nw))
    nh = max(1, min(h, nh))
    return (x + (w - nw) // 2, y + (h - nh) // 2, nw, nh)


def letterbox_rgb(rgb: np.ndarray, box_w: int, box_h: int,
                  fill: tuple[int, int, int] = (10, 12, 14),
                  dar: float = DAR) -> np.ndarray:
    """Scale ``rgb`` into a ``box_w×box_h`` canvas, keeping a 4:3 viewport."""
    canvas = np.zeros((int(box_h), int(box_w), 3), dtype=np.uint8)
    canvas[:] = fill
    if rgb is None or rgb.size == 0:
        return canvas
    img = rgb
    if img.ndim == 2:
        g = np.clip(img * (255.0 if float(np.max(img)) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        img = np.repeat(g[:, :, None], 3, axis=2)
    elif img.dtype != np.uint8:
        img = np.clip(img * (255.0 if float(np.max(img)) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    _, _, vw, vh = fit_dar_rect((0, 0, box_w, box_h), dar)
    fitted = cv2.resize(img, (vw, vh), interpolation=cv2.INTER_AREA)
    x = (box_w - vw) // 2
    y = (box_h - vh) // 2
    canvas[y:y + vh, x:x + vw] = fitted
    return canvas
