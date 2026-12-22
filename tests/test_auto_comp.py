import os
from pathlib import Path

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from crtpass.calibrate import identity_calibration
from crtpass.config import load_config
from crtpass.ui.app import TouchApp, _init_pygame
from crtpass.ui.session import UiSession
from crtpass.ui import theme as T


def _cfg(tmp_path):
    return load_config(None, {
        "backend": {"display": "simulator", "camera": "simulator"},
        "paths": {"work": str(tmp_path / "work"),
                  "calibration": str(tmp_path / "work" / "calibration.npz")},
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


def test_auto_comp_defaults_off(app):
    assert app.session.auto_comp is False
    labels = [b.label for b in app.align.buttons]
    assert "AUTO COMP: OFF" in labels


def test_saved_calibration_not_applied_while_off(app, tmp_path):
    app.session.grab_preview()
    raw = app.session.last_preview.copy()
    cal = identity_calibration(app.session.layout)
    # a non-identity correction: crush the image so ON vs OFF is obvious
    cal.white = np.full_like(cal.white, 0.5)
    cal.black = np.zeros_like(cal.black)
    path = Path(app.session.cfg["paths"]["calibration"])
    cal.save(path)
    app.session.calib = cal
    off = app.session.compensation_preview(raw)
    assert np.allclose(off, raw)
    app.session.set_auto_comp(True)
    on = app.session.compensation_preview(raw)
    assert on.shape == raw.shape
    assert float(np.mean(np.abs(on - raw))) > 0.01
    app.session.set_auto_comp(False)
    again = app.session.compensation_preview(raw)
    assert np.allclose(again, raw)


def test_toggle_and_tab_or_overscan_do_not_silently_enable(app):
    assert app.session.auto_comp is False
    # ALIGN AUTO COMP button is the first right-column control
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(650, 70)))
    assert app.session.auto_comp is True
    app.set_mode("CALIB")
    assert app.session.auto_comp is True
    app.session.nudge_overscan("left", 2)
    assert app.session.auto_comp is True
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(200, 20)))
    assert app.mode == "ALIGN"
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(650, 70)))
    assert app.session.auto_comp is False
    app.set_mode("TONE")
    app.set_mode("ALIGN")
    app.session.reset_overscan()
    assert app.session.auto_comp is False


def test_preview_pump_delivers_live_frame(app):
    # give the background pump a moment to publish a frame
    import time
    deadline = time.time() + 2.0
    while time.time() < deadline:
        app.session.grab_preview()
        if float(np.max(app.session.last_preview)) > 1e-3:
            break
        time.sleep(0.02)
    assert float(np.max(app.session.last_preview)) > 1e-3
    assert app.session.cfg["ui"]["preview_fps"] >= 20
