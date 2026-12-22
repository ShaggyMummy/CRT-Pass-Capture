"""Composite-1 overscan safe-area for the Curtis 4:3 CRT.

The tube crops the outer edges of the 720×480 / 720×240 framebuffer. Overscan
margins (left, right, top, bottom in pixels) define an inner safe rectangle.
Every Composite-1 frame is scaled into a 4:3 viewport inside that rectangle;
pixels outside the safe area stay black. ALIGN draws a bright border on the
safe-area edge so each margin can be dialled up to the CRT bezel.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .aspect import to_square_pixels

MAX_MARGIN_FRAC = 0.30  # keep at least 40% of each axis active


FINE_ROT_DEG = 0.05
COARSE_ROT_DEG = 0.5
MAX_ROT_DEG = 8.0


@dataclass
class Overscan:
    left: int = 0
    right: int = 0
    top: int = 0
    bottom: int = 0
    rotation_deg: float = 0.0
    lock_left: bool = False
    lock_right: bool = False
    lock_top: bool = False
    lock_bottom: bool = False
    lock_rotation: bool = False

    def as_dict(self) -> dict:
        return {
            "left": int(self.left),
            "right": int(self.right),
            "top": int(self.top),
            "bottom": int(self.bottom),
            "rotation_deg": round(float(self.rotation_deg), 3),
            "lock_left": bool(self.lock_left),
            "lock_right": bool(self.lock_right),
            "lock_top": bool(self.lock_top),
            "lock_bottom": bool(self.lock_bottom),
            "lock_rotation": bool(self.lock_rotation),
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "Overscan":
        data = data or {}
        return cls(
            left=int(data.get("left", 0) or 0),
            right=int(data.get("right", 0) or 0),
            top=int(data.get("top", 0) or 0),
            bottom=int(data.get("bottom", 0) or 0),
            rotation_deg=float(data.get("rotation_deg", 0.0) or 0.0),
            lock_left=bool(data.get("lock_left", False)),
            lock_right=bool(data.get("lock_right", False)),
            lock_top=bool(data.get("lock_top", False)),
            lock_bottom=bool(data.get("lock_bottom", False)),
            lock_rotation=bool(data.get("lock_rotation", False)),
        )

    def clamp(self, width: int, height: int) -> "Overscan":
        max_x = max(0, int(width * MAX_MARGIN_FRAC))
        max_y = max(0, int(height * MAX_MARGIN_FRAC))
        left = int(np.clip(self.left, 0, max_x))
        right = int(np.clip(self.right, 0, max_x))
        top = int(np.clip(self.top, 0, max_y))
        bottom = int(np.clip(self.bottom, 0, max_y))
        if left + right >= width - 8:
            right = max(0, width - 8 - left)
        if top + bottom >= height - 8:
            bottom = max(0, height - 8 - top)
        rot = float(np.clip(self.rotation_deg, -MAX_ROT_DEG, MAX_ROT_DEG))
        return Overscan(left, right, top, bottom, rot,
                        self.lock_left, self.lock_right, self.lock_top,
                        self.lock_bottom, self.lock_rotation)

    def nudge(self, edge: str, delta: int, width: int, height: int) -> "Overscan":
        cur = self.clamp(width, height)
        vals = cur.as_dict()
        if edge not in ("left", "right", "top", "bottom"):
            raise ValueError(f"unknown overscan edge {edge!r}")
        if getattr(cur, f"lock_{edge}"):
            return cur
        vals[edge] = int(vals[edge]) + int(delta)
        return Overscan.from_dict(vals).clamp(width, height)

    def nudge_rotation(self, delta_deg: float, width: int, height: int) -> "Overscan":
        cur = self.clamp(width, height)
        if cur.lock_rotation:
            return cur
        cur.rotation_deg = float(cur.rotation_deg) + float(delta_deg)
        return cur.clamp(width, height)

    def toggle_lock(self, name: str) -> "Overscan":
        key = f"lock_{name}"
        if not hasattr(self, key):
            raise ValueError(f"unknown lock {name!r}")
        setattr(self, key, not bool(getattr(self, key)))
        return self

    def reset_unlocked(self) -> "Overscan":
        fresh = Overscan(
            left=self.left if self.lock_left else 0,
            right=self.right if self.lock_right else 0,
            top=self.top if self.lock_top else 0,
            bottom=self.bottom if self.lock_bottom else 0,
            rotation_deg=self.rotation_deg if self.lock_rotation else 0.0,
            lock_left=self.lock_left, lock_right=self.lock_right,
            lock_top=self.lock_top, lock_bottom=self.lock_bottom,
            lock_rotation=self.lock_rotation,
        )
        return fresh

    def safe_rect(self, width: int, height: int) -> tuple[int, int, int, int]:
        c = self.clamp(width, height)
        x, y = c.left, c.top
        w = max(8, width - c.left - c.right)
        h = max(8, height - c.top - c.bottom)
        return (x, y, w, h)

    def active(self) -> bool:
        return any((self.left, self.right, self.top, self.bottom)) or abs(self.rotation_deg) > 1e-6


def content_rect(overscan: Overscan, width: int, height: int) -> tuple[int, int, int, int]:
    """Viewport inside the safe rect that keeps the CRT's 4:3 display aspect.

    The framebuffer itself is already shown as 4:3 by the tube, so the content
    rect preserves the native ``width/height`` pixel aspect rather than treating
    framebuffer pixels as square.
    """
    sx, sy, sw, sh = overscan.safe_rect(width, height)
    target = float(width) / float(height)
    if sw / max(sh, 1) > target:
        nw, nh = int(round(sh * target)), sh
    else:
        nw, nh = sw, int(round(sw / target))
    nw = max(1, min(sw, nw))
    nh = max(1, min(sh, nh))
    return (sx + (sw - nw) // 2, sy + (sh - nh) // 2, nw, nh)


def apply_overscan(frame: np.ndarray, overscan: Overscan, *, border: bool = False) -> np.ndarray:
    """Place ``frame`` into the 4:3 safe viewport; black outside the safe area."""
    src = np.asarray(frame, dtype=np.float32)
    if src.ndim == 3:
        src = src.mean(axis=2)
    h, w = src.shape
    ov = overscan.clamp(w, h)
    out = np.zeros((h, w), dtype=np.float32)
    vx, vy, vw, vh = content_rect(ov, w, h)
    fitted = cv2.resize(src, (vw, vh), interpolation=cv2.INTER_AREA
                        if vw < w or vh < h else cv2.INTER_LINEAR)
    out[vy:vy + vh, vx:vx + vw] = np.clip(fitted, 0.0, 1.0)
    if abs(ov.rotation_deg) > 1e-6:
        cx = vx + vw / 2.0
        cy = vy + vh / 2.0
        M = cv2.getRotationMatrix2D((cx, cy), float(ov.rotation_deg), 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if border:
        sx, sy, sw, sh = ov.safe_rect(w, h)
        t = 2
        out[sy:sy + t, sx:sx + sw] = 1.0
        out[sy + sh - t:sy + sh, sx:sx + sw] = 1.0
        out[sy:sy + sh, sx:sx + t] = 1.0
        out[sy:sy + sh, sx + sw - t:sx + sw] = 1.0
    return out


def load_overscan(cfg: dict, sidecar: str | Path | None = None) -> Overscan:
    """Config values, overridden by a sidecar JSON file when it exists."""
    ov = Overscan.from_dict((cfg.get("ui") or {}).get("overscan"))
    path = Path(sidecar) if sidecar else None
    if path is None:
        work = (cfg.get("paths") or {}).get("work")
        if work:
            path = Path(work) / "overscan.json"
    if path is not None and path.exists():
        try:
            ov = Overscan.from_dict(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return ov


def save_overscan(overscan: Overscan, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overscan.as_dict(), indent=2) + "\n")
    return path


class OverscanDisplay:
    """Display wrapper that applies the live overscan safe-area on every show."""

    def __init__(self, inner, get_overscan, draw_border):
        self.inner = inner
        self.get_overscan = get_overscan
        self.draw_border = draw_border
        self.width = inner.width
        self.height = inner.height
        self.last_shown = np.zeros((self.height, self.width), np.float32)

    def show(self, frame: np.ndarray) -> None:
        ov = self.get_overscan()
        border = bool(self.draw_border())
        shown = apply_overscan(frame, ov, border=border)
        self.last_shown = shown
        self.inner.show(shown)

    def close(self) -> None:
        self.inner.close()

    def __getattr__(self, name):
        return getattr(self.inner, name)
