import json

import numpy as np
import pytest

from crtpass.aspect import to_square_pixels
from crtpass.overscan import (Overscan, apply_overscan, content_rect, load_overscan,
                              save_overscan)


def test_safe_rect_and_clamp():
    ov = Overscan(left=20, right=16, top=10, bottom=12).clamp(720, 480)
    assert ov.safe_rect(720, 480) == (20, 10, 684, 458)
    huge = Overscan(left=400, right=400, top=300, bottom=300).clamp(720, 480)
    assert huge.left <= int(720 * 0.30)
    assert huge.top <= int(480 * 0.30)
    x, y, w, h = huge.safe_rect(720, 480)
    assert w >= 8 and h >= 8


def test_nudge_and_reset_values():
    ov = Overscan().nudge("left", 4, 720, 480).nudge("bottom", 6, 720, 480)
    assert ov.left == 4 and ov.bottom == 6
    ov = ov.nudge("left", -10, 720, 480)
    assert ov.left == 0


def test_apply_overscan_black_border_and_43_content():
    frame = np.ones((480, 720), np.float32)
    ov = Overscan(left=24, right=24, top=16, bottom=16)
    out = apply_overscan(frame, ov, border=True)
    assert out.shape == (480, 720)
    assert float(out[0, 0]) == 0.0
    assert float(out[8, 8]) == 0.0
    sx, sy, sw, sh = ov.safe_rect(720, 480)
    assert float(out[sy, sx]) == 1.0  # safe-area border
    vx, vy, vw, vh = content_rect(ov, 720, 480)
    # framebuffer aspect 720/480 is what the CRT shows as 4:3
    assert vw / vh == pytest.approx(720 / 480, abs=0.03)
    sq = to_square_pixels(out)
    assert sq.shape == (480, 640)
    # interior of the viewport is the scaled white field
    assert float(out[vy + vh // 2, vx + vw // 2]) > 0.9


def test_zero_overscan_keeps_full_frame_content():
    frame = np.linspace(0, 1, 720 * 480, dtype=np.float32).reshape(480, 720)
    out = apply_overscan(frame, Overscan(), border=False)
    assert out.shape == frame.shape
    assert float(np.mean(np.abs(out - frame))) < 0.02


def test_overscan_save_load_sidecar_overrides_config(tmp_path):
    cfg = {"ui": {"overscan": {"left": 2, "right": 2, "top": 1, "bottom": 1}},
           "paths": {"work": str(tmp_path)}}
    loaded = load_overscan(cfg)
    assert loaded.left == 2
    save_overscan(Overscan(8, 6, 4, 4), tmp_path / "overscan.json")
    again = load_overscan(cfg)
    assert again.left == 8 and again.right == 6 and again.rotation_deg == 0.0
    assert again.lock_left is False
    raw = json.loads((tmp_path / "overscan.json").read_text())
    assert raw["left"] == 8
