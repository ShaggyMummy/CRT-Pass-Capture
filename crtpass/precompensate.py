"""Pre-compensate the frame sent to Composite-1.

The touchscreen overlay and the camera preview stay unmodified. Curve, corner
pin, overscan, rotation and tone are applied to the outgoing CRT frame so the
physical tube and the raw camera view move toward the ideal reference.
"""
from __future__ import annotations

import numpy as np

from .manual_calib import ManualCalib, apply_manual_calib
from .overscan import Overscan, apply_overscan
from .scopes import apply_lift_gamma_gain


def apply_output_tone(frame: np.ndarray, *, black: float = 0.0, white: float = 1.0,
                      contrast: float = 1.0, lift: float = 0.0, gamma: float = 1.0,
                      gain: float = 1.0) -> np.ndarray:
    """Apply the TONE controls to the signal that will be shown on the CRT."""
    x = np.asarray(frame, dtype=np.float32)
    if x.ndim == 3:
        x = x.mean(axis=2)
    span = max(1e-3, float(white) - float(black))
    x = np.clip((x - float(black)) / span, 0.0, 1.0)
    x = np.clip((x - 0.5) * float(contrast) + 0.5, 0.0, 1.0)
    return apply_lift_gamma_gain(x, lift, gamma, gain)


def tone_is_identity(*, black: float, white: float, contrast: float,
                     lift: float, gamma: float, gain: float) -> bool:
    return (abs(black) < 1e-6 and abs(white - 1.0) < 1e-6 and abs(contrast - 1.0) < 1e-6
            and abs(lift) < 1e-6 and abs(gamma - 1.0) < 1e-6 and abs(gain - 1.0) < 1e-6)


def precompensate(frame: np.ndarray, *, overscan: Overscan, manual: ManualCalib,
                  black: float = 0.0, white: float = 1.0, contrast: float = 1.0,
                  lift: float = 0.0, gamma: float = 1.0, gain: float = 1.0,
                  border: bool = False) -> np.ndarray:
    """Return the Composite-1 frame for an ideal source frame."""
    src = np.asarray(frame, dtype=np.float32)
    if src.ndim == 3:
        src = src.mean(axis=2)
    if not tone_is_identity(black=black, white=white, contrast=contrast,
                            lift=lift, gamma=gamma, gain=gain):
        src = apply_output_tone(src, black=black, white=white, contrast=contrast,
                                lift=lift, gamma=gamma, gain=gain)
    if manual is not None and manual.active():
        src = apply_manual_calib(src, manual)
    return apply_overscan(src, overscan, border=border)


class PrecompensateDisplay:
    """Display wrapper: every ``show`` pre-compensates before it reaches the CRT."""

    precompensates = True

    def __init__(self, inner, get_state):
        self.inner = inner
        self.get_state = get_state
        self.width = inner.width
        self.height = inner.height
        self.last_shown = np.zeros((self.height, self.width), np.float32)
        self.last_ideal = self.last_shown

    def show(self, frame: np.ndarray) -> None:
        state = self.get_state()
        shown = precompensate(
            frame,
            overscan=state["overscan"],
            manual=state["manual"],
            black=state["black"],
            white=state["white"],
            contrast=state["contrast"],
            lift=state["lift"],
            gamma=state["gamma"],
            gain=state["gain"],
            border=bool(state.get("border", False)),
        )
        self.last_ideal = np.asarray(frame, dtype=np.float32)
        self.last_shown = shown
        self.inner.show(shown)

    def close(self) -> None:
        self.inner.close()

    def __getattr__(self, name):
        return getattr(self.inner, name)
