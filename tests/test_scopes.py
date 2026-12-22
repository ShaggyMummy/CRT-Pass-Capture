import numpy as np
import pytest

from crtpass.overlay import blend_overlay, focus_loupe, side_by_side
from crtpass.scopes import (apply_lift_gamma_gain, clipping_stats, downscale,
                            field_exposure_seconds, laplacian_sharpness, luma_histogram,
                            render_histogram_rgb, render_waveform_rgb, scope_roi, waveform)


def test_histogram_normalised_and_peak():
    img = np.zeros((40, 60), np.float32)
    img[:, 30:] = 1.0
    hist = luma_histogram(img, bins=16)
    assert hist.shape == (16,)
    assert hist.max() == pytest.approx(1.0)
    assert hist[0] > 0 and hist[-1] > 0


def test_clipping_and_waveform():
    crushed = np.zeros((32, 48), np.float32)
    stats = clipping_stats(crushed)
    assert stats.black_clipped
    bright = np.ones((32, 48), np.float32)
    assert clipping_stats(bright).white_clipped
    mid = np.full((32, 48), 0.5, np.float32)
    ok = clipping_stats(mid)
    assert not ok.black_clipped and not ok.white_clipped
    wfm = waveform(mid, width=32, height=24)
    assert wfm.shape == (24, 32)
    assert wfm.max() > 0


def test_focus_meter_sharper_on_edges():
    blur = np.full((48, 64), 0.5, np.float32)
    sharp = blur.copy()
    sharp[:, 32:] = 1.0
    assert laplacian_sharpness(sharp) > laplacian_sharpness(blur)


def test_downscale_and_scope_roi():
    img = np.linspace(0, 1, 80 * 60, dtype=np.float32).reshape(60, 80)
    small = downscale(img, 40, 30)
    assert small.shape == (30, 40)
    roi = scope_roi(img, margin=0.2)
    assert roi.shape[0] < img.shape[0] and roi.shape[1] < img.shape[1]


def test_lift_gamma_gain_and_field_exposure():
    img = np.array([[0.0, 0.5, 1.0]], np.float32)
    out = apply_lift_gamma_gain(img, lift=0.1, gamma=1.0, gain=1.0)
    assert out[0, 0] == pytest.approx(0.1)
    assert field_exposure_seconds(1) == pytest.approx(1 / 59.94)
    assert field_exposure_seconds(2) == pytest.approx(2 / 59.94)
    with pytest.raises(ValueError):
        field_exposure_seconds(0)


def test_scope_renderers_are_rgb_uint8():
    hist = luma_histogram(np.random.rand(20, 30).astype(np.float32), bins=16)
    rgb = render_histogram_rgb(hist, 64, 24, clipping_stats(np.zeros((8, 8), np.float32)))
    assert rgb.shape == (24, 64, 3) and rgb.dtype == np.uint8
    wfm = render_waveform_rgb(waveform(np.full((16, 16), 0.4, np.float32), 16, 12), 64, 24)
    assert wfm.shape == (24, 64, 3)


def test_overlay_diff_loupe_and_side_by_side():
    cam = np.linspace(0, 1, 40 * 30, dtype=np.float32).reshape(30, 40)
    pat = np.flipud(cam)
    blend = blend_overlay(cam, pat, opacity=0.5)
    assert blend.shape == (30, 40, 3) and blend.dtype == np.uint8
    diff = blend_overlay(cam, pat, invert_diff=True)
    assert diff[..., 0].mean() > 10
    loupe = focus_loupe(cam, crop=16, scale=2)
    assert loupe.ndim == 3 and loupe.shape[0] == 32
    pair = side_by_side(cam, pat, 100, 40)
    assert pair.shape == (40, 100, 3)
