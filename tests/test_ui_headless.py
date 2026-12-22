import os
from pathlib import Path

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from crtpass.cli import make_test_clip
from crtpass.config import load_config
from crtpass.display.routing import choose_display_mode, parse_wlr_randr
from crtpass.ui.app import TouchApp, _init_pygame
from crtpass.ui.session import UiSession
from crtpass.ui import theme as T


WLR_SAMPLE = """
Composite-1 "Curtis CRT"
  Position: 0,0
  720x480@59.940 Hz (current)
DSI-1 "Official 7 inch"
  Position: 720,0
  800x480@60.030 Hz (current)
"""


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


def test_parse_wlr_randr_dual_outputs():
    outs = parse_wlr_randr(WLR_SAMPLE)
    names = {o.name: o for o in outs}
    assert names["Composite-1"].width == 720 and names["Composite-1"].x == 0
    assert names["DSI-1"].width == 800 and names["DSI-1"].x == 720


def test_choose_display_mode_headless_and_sim():
    assert choose_display_mode("auto", sim=True, headless=True) == "headless"
    assert choose_display_mode("labwc", sim=False, headless=False) == "labwc"
    assert choose_display_mode("window", sim=True, headless=False) == "window"


def test_headless_render_is_800x480(app):
    app.tick_preview()
    surf = app.draw()
    assert surf.get_size() == (800, 480)
    # dark studio background, not an empty white buffer
    arr = pygame.surfarray.array3d(surf)
    assert arr.mean() < 80


def test_tab_touch_switches_modes(app):
    # six tabs across the 800 px bar: CAMERA ALIGN CALIB TONE RUN CLIPS
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(60, 20)))
    assert app.mode == "CAMERA"
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(330, 20)))
    assert app.mode == "CALIB"
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(460, 20)))
    assert app.mode == "TONE"
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(600, 20)))
    assert app.mode == "RUN"
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(740, 20)))
    assert app.mode == "CLIPS"
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(200, 20)))
    assert app.mode == "ALIGN"


def test_align_pattern_and_diff_toggle(app):
    # AUTO COMP sits at the top of the right column; STAR is the second pattern button
    app.set_mode("ALIGN")
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(650, 160)))
    assert app.session.pattern_name == "siemens"
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(560, 340)))
    assert app.invert_diff is True
    app.tick_preview()
    surf = app.draw()
    assert surf.get_size() == (800, 480)


def test_geometry_and_tone_calibration_from_session(app):
    metrics = app.session.run_geometry_calibration()
    assert metrics["ok"] is True
    assert metrics["status"] == "pass"
    assert Path(app.session.cfg["paths"]["calibration"]).exists()
    info = app.session.run_tone_calibration()
    assert info["status"] == "pass"
    assert app.session.calib.tone_lut is not None
    app.set_mode("CALIB")
    app.tick_preview()
    assert app.draw().get_size() == (800, 480)


def test_run_monitor_start_pause_stop_with_short_clip(app, tmp_path):
    clip = make_test_clip(tmp_path / "clip.mkv", 24, seconds=0.25, audio=False)
    app.session.input_path = str(clip)
    app.session.set_auto_comp(True)
    app.session.start_run()
    assert app.session._run_thread is not None
    app.session.pause_run()
    assert app.session.monitor.paused
    app.session.pause_run()
    assert not app.session.monitor.paused
    app.session._run_thread.join(timeout=30)
    assert not app.session._run_thread.is_alive()
    assert app.session.monitor.captures_done > 0
    app.set_mode("RUN")
    assert app.draw().get_size() == (800, 480)


def test_screenshot_helper_writes_png(app, tmp_path):
    app.tick_preview()
    path = app.save_png(tmp_path / "align.png")
    assert path.exists() and path.stat().st_size > 1000
    img = pygame.image.load(str(path))
    assert img.get_size() == (800, 480)
