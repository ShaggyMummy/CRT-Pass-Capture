import numpy as np
import pytest

from crtpass.aspect import (fit_dar_rect, letterbox_rgb, needs_dar_correction,
                            pixel_aspect, square_pixel_size, to_square_pixels)
from crtpass.layout import Layout
from crtpass.overlay import side_by_side
from crtpass.patterns import render_pattern


def test_ntsc_pixel_aspect_and_square_canvas():
    assert pixel_aspect(720, 480) == pytest.approx(8 / 9)
    assert pixel_aspect(720, 240) == pytest.approx(4 / 9)
    assert square_pixel_size(720, 480) == (640, 480)
    assert square_pixel_size(720, 240) == (320, 240)
    assert needs_dar_correction(720, 480)
    assert needs_dar_correction(720, 240)
    assert not needs_dar_correction(640, 480)


def test_grid_cells_are_square_in_display_space():
    lay = Layout()
    grid = render_pattern("grid", lay.width, lay.height, lay)
    sq = to_square_pixels(grid)
    assert sq.shape == (480, 640)
    # after restoring square pixels, horizontal and vertical line pitch match
    row = sq[240]
    col = sq[:, 320]
    def _pitch(line):
        hits = np.where(line > 0.7)[0]
        diffs = np.diff(hits)
        diffs = diffs[diffs > 2]
        return float(np.median(diffs)) if diffs.size else 0.0
    assert _pitch(row) == pytest.approx(_pitch(col), abs=2.0)


def test_siemens_star_is_round_in_display_space():
    lay = Layout()
    star = render_pattern("siemens", lay.width, lay.height, lay)
    sq = to_square_pixels(star)
    cy, cx = 240, 320
    # sample a ring; radius in x and y should hit the same spoke boundary scale
    yy, xx = np.mgrid[0:480, 0:640]
    r = np.hypot(xx - cx, yy - cy)
    ring = (r > 80) & (r < 90)
    # a round star has similar energy in left/right vs up/down wedges
    left = sq[ring & (xx < cx - 40)].mean()
    right = sq[ring & (xx > cx + 40)].mean()
    up = sq[ring & (yy < cy - 40)].mean()
    down = sq[ring & (yy > cy + 40)].mean()
    assert abs(left - right) < 0.15
    assert abs(up - down) < 0.15
    assert abs(((left + right) / 2) - ((up + down) / 2)) < 0.15


def test_letterbox_and_fit_keep_43():
    x, y, w, h = fit_dar_rect((0, 0, 504, 300))
    assert w / h == pytest.approx(4 / 3, abs=0.02)
    assert w <= 504 and h <= 300
    rgb = np.full((480, 720, 3), 200, np.uint8)
    boxed = letterbox_rgb(rgb, 504, 300)
    assert boxed.shape == (300, 504, 3)
    # pillarbox bars stay dark
    assert boxed[:, 0].mean() < 20
    assert boxed[150, 252].mean() > 150


def test_side_by_side_letterboxes_each_pane():
    left = np.ones((480, 720), np.float32)
    right = np.ones((480, 720), np.float32) * 0.5
    pair = side_by_side(left, right, 768, 210)
    assert pair.shape == (210, 768, 3)
    # outer edges of each half are letterbox fill, not stretched content
    assert pair[:, 0].mean() < 30
