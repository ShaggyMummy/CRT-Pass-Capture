"""Lightweight video scopes for the 800×480 touch UI.

All functions operate on a downscaled float32 luma buffer in [0, 1] so the
Pi 3B+ can refresh histogram, waveform and a Laplacian focus meter at
setup-mode preview rates without touching the full camera frame twice.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def as_luma(image: np.ndarray) -> np.ndarray:
    """Return a 2-D float32 luma image in [0, 1]."""
    img = np.asarray(image)
    if img.ndim == 3:
        img = img[..., :3].astype(np.float32).mean(axis=2)
    else:
        img = img.astype(np.float32)
    if img.size and float(np.max(img)) > 1.5:
        img = img / 255.0
    return np.clip(img, 0.0, 1.0)


def scope_roi(image: np.ndarray, margin: float = 0.16) -> np.ndarray:
    """Centre crop used for scopes so the dark camera surround does not dominate."""
    luma = as_luma(image)
    h, w = luma.shape
    dy, dx = int(h * margin), int(w * margin)
    if h - 2 * dy < 8 or w - 2 * dx < 8:
        return luma
    return luma[dy:h - dy, dx:w - dx]


def downscale(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Area-resize a luma (or RGB) image to the working preview size."""
    luma = as_luma(image)
    if luma.shape[1] == width and luma.shape[0] == height:
        return luma
    return cv2.resize(luma, (int(width), int(height)), interpolation=cv2.INTER_AREA)


def luma_histogram(image: np.ndarray, bins: int = 64) -> np.ndarray:
    """Normalised luma histogram. ``bins`` is kept small for the 800 px UI."""
    luma = as_luma(image)
    hist, _ = np.histogram(luma, bins=int(bins), range=(0.0, 1.0))
    hist = hist.astype(np.float32)
    peak = float(hist.max()) if hist.size else 0.0
    if peak > 0:
        hist /= peak
    return hist


@dataclass(frozen=True)
class ClipStats:
    black_pct: float   # fraction of pixels at or below the black clip
    white_pct: float   # fraction of pixels at or above the white clip
    mean: float
    p01: float
    p10: float
    p90: float
    p99: float

    @property
    def black_clipped(self) -> bool:
        """True when shadows are crushed across the frame, not just a black patch."""
        return self.p10 <= 0.004 and self.mean < 0.20

    @property
    def white_clipped(self) -> bool:
        """True when highlights are stuck at the ceiling."""
        return self.p99 >= 0.996 and self.p90 >= 0.98 and self.white_pct > 0.08


def clipping_stats(image: np.ndarray, black: float = 0.02, white: float = 0.98) -> ClipStats:
    luma = as_luma(image)
    if luma.size == 0:
        return ClipStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return ClipStats(
        black_pct=float(np.mean(luma <= black)),
        white_pct=float(np.mean(luma >= white)),
        mean=float(np.mean(luma)),
        p01=float(np.percentile(luma, 1)),
        p10=float(np.percentile(luma, 10)),
        p90=float(np.percentile(luma, 90)),
        p99=float(np.percentile(luma, 99)),
    )


def waveform(image: np.ndarray, width: int = 256, height: int = 96) -> np.ndarray:
    """Luma waveform monitor: columns of the image become vertical traces.

    Returns a float32 image in [0, 1] of shape (height, width) with 0 at the
    bottom (black) and 1 at the top (white), matching a classic WFM.
    """
    luma = as_luma(image)
    h, w = luma.shape
    width, height = int(width), int(height)
    out = np.zeros((height, width), dtype=np.float32)
    if h == 0 or w == 0:
        return out
    xs = np.linspace(0, w - 1, width).astype(np.int32)
    for i, x in enumerate(xs):
        col = luma[:, x]
        # bin the column into `height` luma levels
        bins = np.clip((col * (height - 1)).astype(np.int32), 0, height - 1)
        counts = np.bincount(bins, minlength=height).astype(np.float32)
        peak = float(counts.max()) if counts.size else 0.0
        if peak > 0:
            counts /= peak
        # row 0 is the top of the image = white
        out[:, i] = counts[::-1]
    # 0% / 100% reference lines
    out[0, :] = np.maximum(out[0, :], 0.35)
    out[-1, :] = np.maximum(out[-1, :], 0.35)
    return out


def laplacian_sharpness(image: np.ndarray, interior: bool = True) -> float:
    """Variance of the Laplacian — a standard live focus / sharpness meter.

    By default the score is taken on the valid interior so warp-border static
    and the dark camera surround cannot inflate the reading.
    """
    luma = scope_roi(image) if interior else as_luma(image)
    if luma.size < 16:
        return 0.0
    lap = cv2.Laplacian(luma, cv2.CV_32F, ksize=3)
    return float(lap.var())


def apply_lift_gamma_gain(image: np.ndarray, lift: float = 0.0, gamma: float = 1.0,
                          gain: float = 1.0) -> np.ndarray:
    """Manual tone tweak: lift (black offset), gamma, then gain."""
    x = as_luma(image)
    x = np.clip(x + float(lift), 0.0, 1.0)
    g = float(gamma) if gamma and gamma > 0 else 1.0
    if g != 1.0:
        x = np.power(x, g)
    x = np.clip(x * float(gain), 0.0, 1.0)
    return x.astype(np.float32)


def render_histogram_rgb(hist: np.ndarray, width: int, height: int,
                         clip: ClipStats | None = None) -> np.ndarray:
    """Draw a histogram as an HxWx3 uint8 image (dark studio colours)."""
    width, height = int(width), int(height)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (18, 20, 22)
    bins = np.asarray(hist, dtype=np.float32).ravel()
    if bins.size == 0:
        return img
    bw = max(1, width // bins.size)
    for i, v in enumerate(bins):
        bh = int(round(float(v) * (height - 4)))
        x0 = i * bw
        x1 = min(width, x0 + max(1, bw - 1))
        color = (90, 200, 120)
        if clip is not None:
            if i == 0 and clip.black_pct > 0.02:
                color = (220, 80, 70)
            if i == bins.size - 1 and clip.white_pct > 0.02:
                color = (230, 190, 60)
        img[height - 2 - bh:height - 2, x0:x1] = color
    # baseline
    img[height - 2:height, :] = (60, 64, 68)
    return img


def render_waveform_rgb(wfm: np.ndarray, width: int, height: int) -> np.ndarray:
    """Colourise a waveform buffer: green traces, amber 0/100% rails."""
    src = cv2.resize(np.asarray(wfm, dtype=np.float32), (int(width), int(height)),
                     interpolation=cv2.INTER_NEAREST)
    img = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    g = np.clip(src * 255.0, 0, 255).astype(np.uint8)
    img[..., 1] = g
    img[..., 0] = (g * 0.25).astype(np.uint8)
    img[0, :] = (210, 170, 50)
    img[-1, :] = (210, 170, 50)
    return img


def field_exposure_seconds(fields: int, field_hz: float = 59.94) -> float:
    """Whole NTSC field multiples: 1 → 1/59.94 s, 2 → 1/29.97 s, etc."""
    fields = int(fields)
    if fields < 1:
        raise ValueError("exposure fields must be >= 1")
    return fields / float(field_hz)
