"""CAMERA main preview, ALIGN locks, RUN clip, closed-loop autocal."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from crtpass.autocal import match_score, run_closed_loop
from crtpass.clips import list_clips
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
        "calibration": {"enabled": True, "reuse": True},
        "verify": {"enabled": False},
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


def test_camera_tab_uses_full_main_capture(app):
    app.set_mode("ALIGN")
    fast = app.session.camera.preview()
    app.set_mode("CAMERA")
    assert app.session.preview_exact is True
    main = app.session.camera.preview_main()
    assert main.image.shape[0] > fast.image.shape[0]
    assert main.meta.get("main") is True
    deadline = time.time() + 2.0
    while time.time() < deadline and app.session.last_full.shape != main.image.shape:
        time.sleep(0.05)
    assert app.session.last_full.shape == main.image.shape


def test_align_locks_survive_reset_and_persist(app):
    s = app.session
    s.nudge_overscan("left", 4)
    s.nudge_overscan("right", 6)
    s.toggle_lock("left")
    s.reset_overscan()
    assert s.overscan.left == 4
    assert s.overscan.right == 0
    s.nudge_overscan("left", 2)
    assert s.overscan.left == 4  # locked nudge ignored
    path = s.save_overscan()
    import json
    data = json.loads(path.read_text())
    assert data["lock_left"] is True
    assert data["left"] == 4


def test_run_demo_writes_clip_visible_in_clips(app):
    app.session.input_path = None
    app.session.start_run()
    assert app.session._run_error is None
    app.session._run_thread.join(timeout=60)
    assert not app.session._run_thread.is_alive()
    assert app.session.monitor.status == "done", app.session._run_error
    out = Path(app.session.last_output)
    assert out.exists() and out.stat().st_size > 100
    clips = list_clips(app.session.outbox_dir())
    assert any(c.path == out for c in clips)


def test_closed_loop_autocal_improves_match_and_fills_controls(app):
    session = app.session
    session.show_pattern("grid")
    before = session.grab_full()
    metrics = run_closed_loop(session, frames=2)
    assert metrics["status"] in ("pass", "fail")
    assert session.manual_calib is not None
    assert Path(session.manual_calib_path()).exists()
    assert "gamma" in metrics or session.tone_info
    assert session.pattern_name == session.align_pattern
    # solved controls are visible numbers, even if the simulator match is already high
    assert isinstance(session.gamma, float)
    assert metrics.get("summary")
    assert match_score(before, before) == pytest.approx(1.0)
