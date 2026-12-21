import numpy as np
import pytest

from crtpass.layout import Layout
from crtpass.patterns import (ALIGN_PATTERNS, charuco_object_points, charuco_reference_map,
                              detect_charuco, render_pattern, step_wedge_rois)


def test_align_patterns_shape_and_range():
    lay = Layout()
    for name in ALIGN_PATTERNS:
        frame = render_pattern(name, lay.width, lay.height, lay)
        assert frame.shape == (lay.height, lay.width)
        assert frame.dtype == np.float32
        assert 0.0 <= float(frame.min()) <= float(frame.max()) <= 1.0
        # fiducials are lit
        x, y, w, h = lay.fiducial_rects[0]
        assert float(frame[y + 4:y + h - 4, x + 4:x + w - 4].mean()) > 0.8


def test_tone_patterns_and_wedge_rois():
    lay = Layout()
    ramp = render_pattern("ramp", lay.width, lay.height, lay)
    wedge = render_pattern("stepwedge", lay.width, lay.height, lay)
    x, y, w, h = lay.content_rect
    assert ramp[y + h // 2, x + 2] < ramp[y + h // 2, x + w - 3]
    rois = step_wedge_rois(lay.width, lay.height, steps=11, layout=lay)
    assert len(rois) == 11
    meds = [float(np.median(wedge[ry:ry + rh, rx:rx + rw])) for rx, ry, rw, rh in rois]
    assert meds[0] < 0.05 and meds[-1] > 0.95
    assert all(meds[i] <= meds[i + 1] + 1e-6 for i in range(len(meds) - 1))


def test_unknown_pattern_raises():
    with pytest.raises(ValueError):
        render_pattern("nope", 64, 48)


def test_charuco_detects_and_maps_to_display():
    lay = Layout()
    board = render_pattern("charuco", lay.width, lay.height, lay)
    detected = detect_charuco(board)
    assert detected is not None
    pts, ids = detected
    assert len(pts) >= 20
    ref = charuco_reference_map(lay.width, lay.height, lay)
    assert len(ref) >= 20
    obj = charuco_object_points(ids, layout=lay)
    assert obj.shape == pts.shape
    assert float(np.max(np.linalg.norm(obj - pts, axis=1))) < 1.0
