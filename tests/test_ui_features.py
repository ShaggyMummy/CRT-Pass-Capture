"""CAMERA / rotation / manual calib / tone / demo RUN / CLIPS."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from crtpass.camera.settings import CameraSettings, load_camera_settings, save_camera_settings
from crtpass.clips import ClipPlayer, list_clips
from crtpass.config import load_config
from crtpass.demo_bars import render_colorbars, write_demo_clip
from crtpass.manual_calib import ManualCalib, apply_manual_calib, load_manual_calib, save_manual_calib
from crtpass.mono import MONO_METHODS, to_mono
from crtpass.overscan import Overscan, apply_overscan
from crtpass.ui.app import TouchApp, _init_pygame
from crtpass.ui.session import UiSession
from crtpass.ui import theme as T


def _cfg(tmp_path):
    return load_config(None, {
        "backend": {"display": "simulator", "camera": "simulator"},
        "paths": {"work": str(tmp_path / "work"),
                  "calibration": str(tmp_path / "work" / "calibration.npz"),
                  "outbox": str(tmp_path / "outbox")},
    })


@pytest.fixture
def app(tmp_path):
    _init_pygame(True)
    pygame.display.set_mode((T.UI_W, T.UI_H))
    session = UiSession(_cfg(tmp_path), sim=True, display_mode="headless", headless=True)
    ui = TouchApp(session)
    yield ui
    session.close()
    pygame.quit()


def test_mono_methods_differ_on_colour_pixel():
    rgb = np.zeros((4, 4, 3), np.float32)
    rgb[..., 0] = 1.0
    rgb[..., 1] = 0.2
    rgb[..., 2] = 0.0
    red = to_mono(rgb, "RED")
    green = to_mono(rgb, "GREEN")
    luma = to_mono(rgb, "LUMA")
    avg = to_mono(rgb, "AVG")
    assert float(red.mean()) == pytest.approx(1.0)
    assert float(green.mean()) == pytest.approx(0.2)
    assert float(avg.mean()) == pytest.approx(0.4)
    assert float(luma.mean()) == pytest.approx(0.299 * 1.0 + 0.587 * 0.2, abs=1e-5)
    assert set(MONO_METHODS) == {"LUMA", "GREEN", "RED", "BLUE", "AVG"}


def test_camera_settings_persist_and_cycle(tmp_path):
    path = tmp_path / "camera.json"
    s = CameraSettings(exposure_s=1 / 60, analogue_gain=2.0, mono="GREEN")
    save_camera_settings(s, path)
    loaded = load_camera_settings({"paths": {"work": str(tmp_path)}}, sidecar=path)
    assert loaded.mono == "GREEN"
    assert loaded.analogue_gain == pytest.approx(2.0)
    loaded.cycle_resolution(1)
    loaded.cycle_fps(1)
    loaded.cycle_shutter(1)
    assert loaded.ae_auto is False


def test_fine_rotation_changes_composite_and_saves(tmp_path):
    frame = np.zeros((480, 720), np.float32)
    frame[200:280, 300:420] = 1.0
    ov = Overscan().nudge_rotation(0.5, 720, 480)
    out = apply_overscan(frame, ov)
    assert out.shape == frame.shape
    assert float(out[0, 0]) == 0.0
    assert not np.allclose(out, apply_overscan(frame, Overscan()))
    from crtpass.overscan import save_overscan, load_overscan
    save_overscan(ov, tmp_path / "overscan.json")
    loaded = load_overscan({}, sidecar=tmp_path / "overscan.json")
    assert loaded.rotation_deg == pytest.approx(0.5)


def test_manual_curve_and_corner_pin_warp():
    frame = np.zeros((120, 160), np.float32)
    frame[40:80, 50:110] = 1.0
    calib = ManualCalib()
    assert np.allclose(apply_manual_calib(frame, calib), frame)
    calib.nudge_curve("k1", 0.2)
    curved = apply_manual_calib(frame, calib)
    assert curved.shape == frame.shape
    assert not np.allclose(curved, frame)
    calib.reset_curve()
    calib.nudge_corner("TL", "x", 8)
    pinned = apply_manual_calib(frame, calib)
    assert not np.allclose(pinned, frame)


def test_manual_calib_roundtrip(tmp_path):
    calib = ManualCalib(k1=0.1, h_bow=-0.05)
    calib.nudge_corner("BR", "y", -3)
    save_manual_calib(calib, tmp_path / "manual_calib.json")
    loaded = load_manual_calib({}, sidecar=tmp_path / "manual_calib.json")
    assert loaded.k1 == pytest.approx(0.1)
    assert loaded.corners["BR"][1] == pytest.approx(-3)


def test_tone_steppers_reset_and_save(app):
    app.set_mode("TONE")
    app.session.gamma = 1.4
    app.session.black_level = 0.1
    app._do("tn:gamma:0.05")
    assert app.session.gamma == pytest.approx(1.45)
    app._do("tn:reset")
    assert app.session.gamma == pytest.approx(1.0)
    assert app.session.black_level == pytest.approx(0.0)
    path = app.session.save_tone()
    assert path.exists()


def test_run_tab_has_no_align_button_and_demo_default(app):
    app.set_mode("RUN")
    labels = [b.label for b in app.run.buttons]
    assert "ALIGN" not in labels
    assert "START" in labels
    bars = render_colorbars(160, 120, t=0.2)
    assert bars.shape == (120, 160, 3)
    later = render_colorbars(160, 120, t=0.8)
    assert not np.array_equal(bars, later)
    path = write_demo_clip(app.session.cfg["paths"]["work"] + "/demo_colorbars.mkv",
                           seconds=0.25, fps=24, width=160, height=120)
    assert path.exists() and path.stat().st_size > 100
    app.session.input_path = None
    demo = app.session.ensure_demo_input()
    assert demo.exists()


def test_clips_browser_empty_and_player(app, tmp_path):
    outbox = Path(app.session.cfg["paths"]["outbox"])
    outbox.mkdir(parents=True, exist_ok=True)
    assert list_clips(outbox) == []
    app.set_mode("CLIPS")
    surf = app.draw()
    assert surf.get_size() == (800, 480)
    clip = write_demo_clip(outbox / "pass.mkv", seconds=0.3, fps=24, width=160, height=120)
    player = ClipPlayer()
    found = player.refresh(outbox)
    assert found and found[0].path == clip
    player.toggle_play()
    frame = player.tick()
    assert frame.ndim == 2
    player.close()


def test_six_tabs_render(app):
    for mode in T.TABS:
        app.set_mode(mode)
        app.tick_preview()
        assert app.draw().get_size() == (800, 480)
