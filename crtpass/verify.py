"""Pass verification: read the marker in a capture and compare with what should be shown."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import homography_from_fiducials, rectify, scale_homography
from .layout import Layout
from .marker import decode_frame


@dataclass
class VerifyResult:
    ok: bool
    reason: str = ""
    rectified: np.ndarray | None = None


def _match_score(capture: np.ndarray, reference: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float32)
    cap = np.asarray(capture, dtype=np.float32)
    if cap.ndim == 3:
        cap = cap.mean(axis=2)
    if ref.ndim == 3:
        ref = ref.mean(axis=2)
    if cap.shape != ref.shape:
        cap = cv2.resize(cap, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    cap = cap - float(cap.mean())
    ref = ref - float(ref.mean())
    denom = float(np.linalg.norm(cap) * np.linalg.norm(ref)) + 1e-6
    corr = float(np.sum(cap * ref) / denom)
    return float(np.clip(0.5 * (corr + 1.0), 0.0, 1.0))


def _marker_strip_matches(rectified: np.ndarray, expected: np.ndarray, layout: Layout) -> bool:
    x, y, w, h = layout.marker_rect
    got = np.asarray(rectified, dtype=np.float32)[y:y + h, x:x + w]
    ref = np.asarray(expected, dtype=np.float32)
    if ref.shape[:2] != (layout.height, layout.width):
        ref = cv2.resize(ref, (layout.width, layout.height), interpolation=cv2.INTER_AREA)
    want = ref[y:y + h, x:x + w]
    if got.size == 0 or want.size == 0:
        return False
    return _match_score(got, want) >= 0.80


class Verifier:
    def __init__(self, layout: Layout, homography: np.ndarray | None, enabled: bool = True,
                 camera_size: tuple[int, int] | None = None):
        self.layout = layout
        self.H = homography
        self.enabled = enabled
        self.camera_size = camera_size

    def rectify(self, capture: np.ndarray) -> np.ndarray:
        src = np.asarray(capture, dtype=np.float32)
        if src.ndim == 3:
            src = src.mean(axis=2)
        h, w = src.shape[:2]
        layout_shape = (self.layout.height, self.layout.width)
        H = self.H
        if H is not None and self.camera_size:
            H = scale_homography(self.H, self.camera_size, (w, h))
        identity = H is not None and np.allclose(H, np.eye(3), atol=1e-5)
        # An identity matrix cannot map a camera-sized frame onto the CRT layout.
        if H is not None and not (identity and (h, w) != layout_shape):
            return rectify(src, H, self.layout)
        if (h, w) == layout_shape:
            return src
        found = homography_from_fiducials(src, self.layout)
        if found is not None:
            return rectify(src, found, self.layout)
        return cv2.resize(src, (self.layout.width, self.layout.height), interpolation=cv2.INTER_AREA)

    def check(self, capture: np.ndarray, pass_name: str, frame_index: int,
              expected: np.ndarray | None = None) -> VerifyResult:
        rect = self.rectify(capture)
        if not self.enabled:
            return VerifyResult(True, "verification disabled", rect)
        m = decode_frame(rect, self.layout)
        if not m.ok:
            # B&W CRT captures can sit a little under the default contrast floor.
            m = decode_frame(rect, self.layout, min_contrast=0.08)
        if m.ok and m.pass_name == pass_name and m.frame_index == frame_index:
            return VerifyResult(True, "ok", rect)
        if m.ok:
            # A readable marker for a different pass is a stale or wrong frame.
            # Do not let a content match override that.
            return VerifyResult(
                False,
                f"marker says {m.pass_name}{m.frame_index}, expected {pass_name}{frame_index}",
                rect)
        reason = f"marker unreadable: {m.reason}"
        # If Composite-1 actually updated, a marginal B&W marker can still be
        # accepted when both the picture and the marker strip match the pass
        # that was just shown. A stale previous pass fails the strip check.
        if expected is not None and _marker_strip_matches(rect, expected, self.layout):
            if _match_score(rect, expected) >= 0.70:
                return VerifyResult(True, "pattern match fallback", rect)
        return VerifyResult(False, reason, rect)
