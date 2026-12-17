"""Calibration: geometry (homography from corner fiducials) and flat-field.

Sequence:
  1. show a white content field (fiducials on) -> geometry + white reference
  2. show a black content field (fiducials on) -> black reference
  3. per-pixel gain = 1 / max(white - black, eps), normalised to its median

Correction applied to every rectified capture:
  linear = clip((img - black) / (white - black), 0, 1) ** (1 / crt_gamma)   [optional gamma]
The exponent 1/gamma undoes the CRT phosphor response so pass values are linear again.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import homography_from_fiducials, rectify
from .layout import Layout

log = logging.getLogger(__name__)


class CalibrationError(RuntimeError):
    pass


@dataclass
class Calibration:
    homography: np.ndarray          # camera -> display
    black: np.ndarray               # rectified black field
    white: np.ndarray               # rectified white field
    crt_gamma: float = 1.0
    apply_gamma: bool = True

    def correct(self, rectified: np.ndarray) -> np.ndarray:
        denom = self.white - self.black
        denom = np.where(np.abs(denom) < 1e-3, 1e-3, denom)
        lin = np.clip((rectified - self.black) / denom, 0.0, 1.0)
        if self.apply_gamma and self.crt_gamma and self.crt_gamma != 1.0:
            lin = lin ** (1.0 / self.crt_gamma)
        return lin.astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, homography=self.homography, black=self.black, white=self.white,
                            meta=json.dumps({"crt_gamma": self.crt_gamma}))

    @classmethod
    def load(cls, path: str | Path, apply_gamma: bool = True) -> "Calibration":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        return cls(z["homography"], z["black"], z["white"], float(meta.get("crt_gamma", 1.0)),
                   apply_gamma)


def _field_check(cap: np.ndarray, layout: Layout, level: float):
    """Reject stale calibration captures: find the fiducials, rectify and compare
    the content area brightness with the field we asked for."""
    H = homography_from_fiducials(cap, layout)
    if H is None:
        return False, "fiducials not found"
    rect = rectify(cap, H, layout)
    x, y, w, h = layout.content_rect
    inner = rect[y + h // 4:y + 3 * h // 4, x + w // 4:x + 3 * w // 4]
    fx, fy, fw, fh = layout.fiducial_rects[0]
    fid = float(np.median(rect[fy + 4:fy + fh - 4, fx + 4:fx + fw - 4]))
    val = float(np.median(inner)) / max(fid, 1e-3)
    if level > 0.5 and val < 0.5:
        return False, f"white field looks dark ({val:.2f})"
    if level < 0.5 and val > 0.5:
        return False, f"black field looks bright ({val:.2f})"
    return True, "ok"


def _capture_field(strategy, layout: Layout, level: float) -> np.ndarray:
    frame = layout.blank()
    layout.draw_fiducials(frame)
    x, y, w, h = layout.content_rect
    frame[y:y + h, x:x + w] = level
    # Calibration fields carry no pass marker, so check the field brightness instead.
    return strategy.acquire(frame, lambda cap: _field_check(cap, layout, level),
                            f"calibration {level}")


def calibrate(strategy, layout: Layout, crt_gamma: float = 1.0, apply_gamma: bool = True,
              average: int = 2) -> Calibration:
    whites, blacks = [], []
    H = None
    for _ in range(max(1, average)):
        wcap = _capture_field(strategy, layout, 1.0)
        if H is None:
            H = homography_from_fiducials(wcap, layout)
            if H is None:
                raise CalibrationError("could not find the four corner fiducials in the white field")
        whites.append(rectify(wcap, H, layout))
        blacks.append(rectify(_capture_field(strategy, layout, 0.0), H, layout))
    white = np.mean(whites, axis=0).astype(np.float32)
    black = np.mean(blacks, axis=0).astype(np.float32)
    x, y, w, h = layout.content_rect
    if float(np.median(white[y:y + h, x:x + w] - black[y:y + h, x:x + w])) < 0.02:
        raise CalibrationError("white and black fields are too similar; check exposure/CRT")
    log.info("calibration ok (gamma %.2f, apply=%s)", crt_gamma, apply_gamma)
    return Calibration(H, black, white, crt_gamma, apply_gamma)


def identity_calibration(layout: Layout) -> Calibration:
    """No correction: used when calibration is disabled (simulator tests only)."""
    return Calibration(np.eye(3, dtype=np.float32),
                       np.zeros((layout.height, layout.width), np.float32),
                       np.ones((layout.height, layout.width), np.float32), 1.0, False)
