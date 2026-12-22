"""Pass verification: read the marker in a capture and compare with what should be shown."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import rectify
from .layout import Layout
from .marker import decode_frame


@dataclass
class VerifyResult:
    ok: bool
    reason: str = ""
    rectified: np.ndarray | None = None


class Verifier:
    def __init__(self, layout: Layout, homography: np.ndarray | None, enabled: bool = True,
                 camera_size: tuple[int, int] | None = None):
        self.layout = layout
        self.H = homography
        self.enabled = enabled
        self.camera_size = camera_size

    def rectify(self, capture: np.ndarray) -> np.ndarray:
        if self.H is None:
            return capture
        from .geometry import scale_homography
        h, w = capture.shape[:2]
        H = self.H
        if self.camera_size:
            H = scale_homography(self.H, self.camera_size, (w, h))
        return rectify(capture, H, self.layout)

    def check(self, capture: np.ndarray, pass_name: str, frame_index: int) -> VerifyResult:
        rect = self.rectify(capture)
        if not self.enabled:
            return VerifyResult(True, "verification disabled", rect)
        m = decode_frame(rect, self.layout)
        if not m.ok:
            return VerifyResult(False, f"marker unreadable: {m.reason}", rect)
        if m.pass_name != pass_name or m.frame_index != frame_index:
            return VerifyResult(
                False,
                f"marker says {m.pass_name}{m.frame_index}, expected {pass_name}{frame_index}",
                rect)
        return VerifyResult(True, "ok", rect)
