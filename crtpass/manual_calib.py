"""Manual CRT curve and 4-corner pin adjustments.

Applied as pre-compensation on the frame sent to Composite-1. The camera
preview and the touchscreen overlay stay unmodified. Persisted to
``work/manual_calib.json``. Corner offsets are in display pixels.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

CORNERS = ("TL", "TR", "BR", "BL")


@dataclass
class ManualCalib:
    k1: float = 0.0
    k2: float = 0.0
    h_bow: float = 0.0
    v_bow: float = 0.0
    corners: dict = field(default_factory=lambda: {c: [0.0, 0.0] for c in CORNERS})

    def as_dict(self) -> dict:
        return {
            "k1": float(self.k1),
            "k2": float(self.k2),
            "h_bow": float(self.h_bow),
            "v_bow": float(self.v_bow),
            "corners": {c: [float(self.corners.get(c, [0, 0])[0]),
                            float(self.corners.get(c, [0, 0])[1])] for c in CORNERS},
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "ManualCalib":
        data = data or {}
        corners = {c: [0.0, 0.0] for c in CORNERS}
        raw = data.get("corners") or {}
        for c in CORNERS:
            if c in raw:
                corners[c] = [float(raw[c][0]), float(raw[c][1])]
        return cls(
            k1=float(data.get("k1", 0.0) or 0.0),
            k2=float(data.get("k2", 0.0) or 0.0),
            h_bow=float(data.get("h_bow", 0.0) or 0.0),
            v_bow=float(data.get("v_bow", 0.0) or 0.0),
            corners=corners,
        )

    def active(self) -> bool:
        if any(abs(v) > 1e-6 for v in (self.k1, self.k2, self.h_bow, self.v_bow)):
            return True
        return any(abs(self.corners[c][0]) > 1e-6 or abs(self.corners[c][1]) > 1e-6 for c in CORNERS)

    def nudge_curve(self, key: str, delta: float) -> "ManualCalib":
        if key not in ("k1", "k2", "h_bow", "v_bow"):
            raise ValueError(f"unknown curve key {key!r}")
        setattr(self, key, float(getattr(self, key)) + float(delta))
        self.k1 = float(np.clip(self.k1, -0.6, 0.6))
        self.k2 = float(np.clip(self.k2, -0.4, 0.4))
        self.h_bow = float(np.clip(self.h_bow, -0.4, 0.4))
        self.v_bow = float(np.clip(self.v_bow, -0.4, 0.4))
        return self

    def nudge_corner(self, corner: str, axis: str, delta: float) -> "ManualCalib":
        corner = corner.upper()
        if corner not in CORNERS:
            raise ValueError(f"unknown corner {corner!r}")
        xy = list(self.corners.get(corner, [0.0, 0.0]))
        if axis.lower() == "x":
            xy[0] = float(np.clip(xy[0] + delta, -80, 80))
        elif axis.lower() == "y":
            xy[1] = float(np.clip(xy[1] + delta, -80, 80))
        else:
            raise ValueError(f"unknown axis {axis!r}")
        self.corners[corner] = xy
        return self

    def reset_curve(self) -> "ManualCalib":
        self.k1 = self.k2 = self.h_bow = self.v_bow = 0.0
        return self

    def reset_corners(self) -> "ManualCalib":
        self.corners = {c: [0.0, 0.0] for c in CORNERS}
        return self


def apply_manual_calib(frame: np.ndarray, calib: ManualCalib) -> np.ndarray:
    """Warp a rectified display-space frame by curve + corner pin."""
    src = np.asarray(frame, dtype=np.float32)
    if src.ndim == 3:
        src = src.mean(axis=2)
    if not calib.active():
        return src
    h, w = src.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    nx = (xx - cx) / max(cx, 1.0)
    ny = (yy - cy) / max(cy, 1.0)
    r2 = nx * nx + ny * ny
    radial = 1.0 + float(calib.k1) * r2 + float(calib.k2) * r2 * r2
    map_x = cx + (xx - cx) * radial + float(calib.h_bow) * (ny * ny) * cx
    map_y = cy + (yy - cy) * radial + float(calib.v_bow) * (nx * nx) * cy
    curved = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    src_pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst_pts = src_pts.copy()
    for i, name in enumerate(CORNERS):
        dx, dy = calib.corners.get(name, [0.0, 0.0])
        dst_pts[i, 0] += float(dx)
        dst_pts[i, 1] += float(dy)
    if np.allclose(src_pts, dst_pts):
        return curved.astype(np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(curved, H, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)


def load_manual_calib(cfg: dict, sidecar: str | Path | None = None) -> ManualCalib:
    path = Path(sidecar) if sidecar else None
    if path is None:
        work = (cfg.get("paths") or {}).get("work")
        if work:
            path = Path(work) / "manual_calib.json"
    if path is not None and path.exists():
        try:
            return ManualCalib.from_dict(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return ManualCalib()


def save_manual_calib(calib: ManualCalib, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calib.as_dict(), indent=2) + "\n")
    return path
