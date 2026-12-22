"""Tone-response / LUT calibration from a captured grayscale step-wedge.

The CRT phosphor plus camera encode a nonlinear mapping from the displayed
code value to the recorded luma. Measuring a step-wedge recovers that curve
and builds a 256-entry LUT that maps captured linearised luma back toward the
displayed target. Manual lift / gamma / gain tweaks sit on top of this LUT.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .layout import Layout
from .patterns import step_wedge_rois
from .scopes import as_luma


@dataclass
class ToneCalibration:
    targets: np.ndarray          # displayed levels, shape (N,)
    measured: np.ndarray         # captured medians, shape (N,)
    lut: np.ndarray              # 256-entry float32 map, captured -> corrected
    gamma: float                 # fitted power-law gamma (informational)
    rms: float                   # RMS error of measured vs a pure gamma curve

    def apply(self, image: np.ndarray) -> np.ndarray:
        x = as_luma(image)
        idx = np.clip(np.round(x * 255.0), 0, 255).astype(np.int32)
        return self.lut[idx].astype(np.float32)


def measure_step_wedge(rectified: np.ndarray, layout: Layout, steps: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Return (targets, measured medians) for each wedge patch."""
    luma = as_luma(rectified)
    rois = step_wedge_rois(layout.width, layout.height, steps=steps, layout=layout)
    targets = np.linspace(0.0, 1.0, len(rois), dtype=np.float32)
    measured = []
    for x, y, w, h in rois:
        patch = luma[y:y + h, x:x + w]
        measured.append(float(np.median(patch)) if patch.size else 0.0)
    return targets, np.asarray(measured, dtype=np.float32)


def fit_gamma(targets: np.ndarray, measured: np.ndarray) -> tuple[float, float]:
    """Fit measured ≈ target ** gamma on the open interval (0, 1)."""
    t = np.asarray(targets, dtype=np.float64)
    m = np.asarray(measured, dtype=np.float64)
    mask = (t > 0.05) & (t < 0.95) & (m > 1e-4) & (m < 0.999)
    if int(mask.sum()) < 2:
        return 1.0, 1.0
    # log(m) = gamma * log(t)  => gamma = mean(log m / log t)  (CRT: light ~ signal^gamma)
    gamma = float(np.mean(np.log(m[mask]) / np.log(t[mask])))
    pred = np.clip(t, 0, 1) ** gamma
    rms = float(np.sqrt(np.mean((pred - m) ** 2)))
    return gamma, rms


def build_lut(targets: np.ndarray, measured: np.ndarray, n: int = 256) -> np.ndarray:
    """Invert the measured response: captured luma -> displayed target."""
    t = np.asarray(targets, dtype=np.float64)
    m = np.asarray(measured, dtype=np.float64)
    # enforce a strictly increasing measured curve so interpolation is defined
    order = np.argsort(m)
    m_s, t_s = m[order], t[order]
    uniq_m, idx = np.unique(m_s, return_index=True)
    uniq_t = t_s[idx]
    if uniq_m.size < 2:
        return np.linspace(0.0, 1.0, n, dtype=np.float32)
    xs = np.linspace(0.0, 1.0, n, dtype=np.float64)
    lut = np.interp(xs, uniq_m, uniq_t, left=uniq_t[0], right=uniq_t[-1])
    return np.clip(lut, 0.0, 1.0).astype(np.float32)


def calibrate_tone(rectified: np.ndarray, layout: Layout, steps: int = 11) -> ToneCalibration:
    targets, measured = measure_step_wedge(rectified, layout, steps=steps)
    gamma, rms = fit_gamma(targets, measured)
    lut = build_lut(targets, measured)
    return ToneCalibration(targets, measured, lut, gamma, rms)
