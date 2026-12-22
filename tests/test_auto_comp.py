"""AUTO COMP was removed; live preview follows manual curve/corners only."""
import os

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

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


def test_auto_comp_toggle_is_gone(app):
    assert not hasattr(app.session, "auto_comp")
    labels = [b.label for b in app.align.buttons] + [b.label for b in app.calib.buttons]
    assert not any("AUTO COMP" in lab for lab in labels)


def test_manual_curve_changes_preview_without_a_comp_toggle(app):
    app.session.grab_preview()
    raw = app.session.last_preview.copy()
    assert np.allclose(app.session.compensation_preview(raw), raw)
    before = app.session.display.last_shown.copy()
    app.session.manual_calib.nudge_curve("k1", 0.2)
    app.session.refresh_crt()
    assert np.allclose(app.session.compensation_preview(raw), raw)
    assert float(np.mean(np.abs(app.session.display.last_shown - before))) > 1e-4
