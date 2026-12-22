import numpy as np
import pytest

from crtpass.calibrate import (Calibration, evaluate_calibration, geometry_from_charuco,
                               identity_calibration, uniformity_metric)
from crtpass.layout import Layout
from crtpass.patterns import render_pattern
from crtpass.tone import build_lut, calibrate_tone, fit_gamma, measure_step_wedge


def test_fit_gamma_recovers_known_curve():
    targets = np.linspace(0, 1, 11)
    measured = targets ** 2.2
    gamma, rms = fit_gamma(targets, measured)
    assert gamma == pytest.approx(2.2, abs=0.05)
    assert rms < 0.02


def test_lut_inverts_measured_response():
    targets = np.linspace(0, 1, 11, dtype=np.float32)
    measured = targets ** 2.0
    lut = build_lut(targets, measured)
    assert lut.shape == (256,)
    # a captured mid-grey that came from signal 0.5 (light 0.25) maps back near 0.5
    idx = int(round(0.25 * 255))
    assert lut[idx] == pytest.approx(0.5, abs=0.05)


def test_tone_cal_on_ideal_wedge():
    lay = Layout()
    wedge = render_pattern("stepwedge", lay.width, lay.height, lay)
    targets, measured = measure_step_wedge(wedge, lay)
    assert len(targets) == 11
    assert measured[0] < 0.05 and measured[-1] > 0.95
    tone = calibrate_tone(wedge, lay)
    assert tone.lut.shape == (256,)
    corrected = tone.apply(wedge)
    x, y, w, h = lay.content_rect
    # after inversion an already-linear wedge stays close to itself
    assert float(np.mean(np.abs(corrected[y:y + h, x:x + w] - wedge[y:y + h, x:x + w]))) < 0.08


def test_geometry_from_charuco_on_drawn_board():
    lay = Layout()
    board = render_pattern("charuco", lay.width, lay.height, lay)
    H, info = geometry_from_charuco(board, lay)
    assert H is not None
    assert info["method"] == "charuco"
    assert info["corners"] >= 20
    assert info["rmse"] < 1.0


def test_calibration_save_load_roundtrip_with_extras(tmp_path):
    lay = Layout(64, 48)
    cal = identity_calibration(lay)
    cal.dist_k1 = -0.05
    cal.tone_lut = np.linspace(0, 1, 256, dtype=np.float32)
    cal.metrics = {"rmse": 0.4, "ok": True}
    cal.camera_size = (96, 72)
    path = tmp_path / "cal.npz"
    cal.save(path)
    loaded = Calibration.load(path, apply_gamma=False)
    assert loaded.dist_k1 == pytest.approx(-0.05)
    assert loaded.tone_lut is not None and loaded.tone_lut.shape == (256,)
    assert loaded.metrics["ok"] is True
    # old-style correct still works
    img = np.full((48, 64), 0.4, np.float32)
    out = loaded.correct(img)
    assert out.shape == img.shape


def test_uniformity_and_evaluate():
    lay = Layout(160, 120)
    white = np.ones((120, 160), np.float32)
    black = np.zeros((120, 160), np.float32)
    assert uniformity_metric(white, black, lay) == pytest.approx(1.0)
    cal = Calibration(np.eye(3), black, white, 1.0, False, metrics={"rmse": 0.5})
    metrics = evaluate_calibration(cal, lay)
    assert metrics["ok"] is True
    bad = Calibration(np.eye(3), black, white * 0.01, 1.0, False, metrics={"rmse": 9.0})
    assert evaluate_calibration(bad, lay)["ok"] is False
