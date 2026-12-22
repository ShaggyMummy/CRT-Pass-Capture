"""Pi bench regressions: demo RUN source, camera reconfigure, CALIB UX."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from crtpass.camera.picamera2_backend import Picamera2Camera
from crtpass.config import load_config
from crtpass.ui.app import TouchApp, _init_pygame
from crtpass.ui.session import UiSession
from crtpass.ui import theme as T


def _cfg(tmp_path):
    return load_config(None, {
        "backend": {"display": "simulator", "camera": "simulator"},
        "paths": {"work": str(tmp_path / "work"),
                  "calibration": str(tmp_path / "work" / "calibration.npz"),
                  "outbox": str(tmp_path / "outbox")},
        "calibration": {"enabled": True},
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


@pytest.mark.parametrize("bad", [None, "", ".", Path("."), Path("")])
def test_start_run_without_input_uses_demo_not_dot(app, monkeypatch, bad):
    probed = []

    def fake_probe(path):
        probed.append(path)
        raise AssertionError(f"ffprobe should not see {path!r} before the demo file exists")

    # First resolve must not probe '.' ; after the demo file is written, probe is allowed.
    real_probe = __import__("crtpass.source", fromlist=["probe"]).probe

    def guarded(path):
        probed.append(str(path))
        assert Path(path).is_file(), path
        assert Path(path).name != "."
        return real_probe(path)

    monkeypatch.setattr("crtpass.source.probe", guarded)
    app.session.input_path = bad
    assert not UiSession.is_source_file(bad)
    src = app.session.resolve_run_source(bad if bad not in (None,) else None)
    assert src.is_file()
    assert src.name == "demo_colorbars.mkv"
    app.session.start_run(bad)
    assert probed, "demo clip should be probed as a real file"
    assert all(Path(p).is_file() and Path(p).name != "." for p in probed)
    app.session.stop_run()
    if app.session._run_thread is not None:
        app.session._run_thread.join(timeout=20)


def test_repeated_start_stop_is_idempotent(app, tmp_path):
    from crtpass.cli import make_test_clip
    clip = make_test_clip(tmp_path / "clip.mkv", 24, seconds=0.2, audio=False)
    app.session.input_path = str(clip)
    for _ in range(3):
        app.session.start_run()
        app.session.start_run()  # second start while running is a no-op
        app.session.stop_run()
        app.session.stop_run()
    assert app.session._run_thread is None or not app.session._run_thread.is_alive()


def test_lores_is_even_and_not_larger_than_main():
    cam = Picamera2Camera.__new__(Picamera2Camera)
    cam._lores_request = (640, 480)
    assert cam._lores_for((640, 480)) is None  # read main instead of a same-size lores
    assert cam._lores_for((1640, 1232)) == (640, 480)
    cam._lores_request = (800, 600)
    lo = cam._lores_for((640, 480))
    assert lo is None or (lo[0] <= 640 and lo[1] <= 480 and lo[0] % 2 == 0 and lo[1] % 2 == 0)


def test_simulator_resolution_switch_including_640(app):
    app.session.camera_settings.width = 640
    app.session.camera_settings.height = 480
    app.session.apply_camera_settings()
    assert (app.session.camera.width, app.session.camera.height) == (640, 480)
    app.session.grab_preview()
    app.session.camera_settings.cycle_resolution(1)
    app.session.apply_camera_settings()
    assert app.session.camera.width >= 160


def test_calib_keeps_and_restores_align_pattern(app):
    app.set_mode("ALIGN")
    app.session.show_pattern("charuco")
    app.set_mode("CALIB")
    assert app.session.pattern_name == "charuco"
    app.set_mode("ALIGN")
    app.set_mode("CALIB")
    assert app.session.pattern_name == "charuco"
    metrics = app.session.run_geometry_calibration()
    assert metrics["status"] in ("pass", "fail")
    assert app.session.pattern_name == "charuco"


def test_curve_and_corners_change_preview_with_auto_comp_off(app):
    app.session.grab_preview()
    raw = app.session.last_preview.copy()
    overlay = app.session.pattern.copy()
    base = app.session.compensation_preview(raw)
    assert np.allclose(base, raw)
    shown = app.session.display.last_shown.copy()
    app.session.manual_calib.nudge_curve("k1", 0.25)
    app.session.refresh_crt()
    curved = app.session.compensation_preview(raw)
    assert np.allclose(curved, raw)
    assert np.allclose(app.session.pattern, overlay)
    assert float(np.mean(np.abs(app.session.display.last_shown - shown))) > 1e-4
    app.session.manual_calib.reset_curve()
    app.session.manual_calib.nudge_corner("TL", "x", 12)
    app.session.refresh_crt()
    pinned = app.session.compensation_preview(raw)
    assert np.allclose(pinned, raw)
    assert float(np.mean(np.abs(app.session.display.last_shown - shown))) > 1e-4


def test_exit_button_stops_the_app(app):
    app._do("app:exit")
    assert app.running is False


def test_ui_action_errors_stay_in_status(app, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("camera unplugged")
    monkeypatch.setattr(app.session, "start_run", boom)
    app._do("run:start")
    assert "camera unplugged" in app._status
    assert app.running is True
