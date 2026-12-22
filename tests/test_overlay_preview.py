import os

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from crtpass.config import load_config
from crtpass.overlay import camera_is_live, preview_overlay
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


def test_preview_overlay_changes_pixels_when_camera_is_live():
    camera = np.full((300, 400), 0.35, np.float32)
    camera[40:80, 40:80] = 0.9
    pattern = np.zeros((480, 720), np.float32)
    pattern[::20, :] = 1.0
    cam_only = preview_overlay(camera, pattern, 400, 300, opacity=0.0)
    blended = preview_overlay(camera, pattern, 400, 300, opacity=0.45)
    pattern_only = preview_overlay(camera, pattern, 400, 300, opacity=1.0)
    assert cam_only.shape == (300, 400, 3)
    assert float(np.mean(np.abs(blended.astype(np.int16) - cam_only.astype(np.int16)))) > 2.0
    assert float(np.mean(np.abs(blended.astype(np.int16) - pattern_only.astype(np.int16)))) > 2.0
    # camera content must survive the blend
    assert blended[60, 60].mean() > cam_only[60, 60].mean() * 0.4


def test_blank_camera_falls_back_to_pattern():
    blank = np.zeros((300, 400), np.float32)
    pattern = np.ones((480, 720), np.float32) * 0.8
    assert not camera_is_live(blank)
    out = preview_overlay(blank, pattern, 400, 300, opacity=0.4)
    assert float(out.mean()) > 100


def test_align_render_overlay_modifies_preview_pixels(app):
    app.tick_preview()
    assert camera_is_live(app.session.last_preview)
    app.opacity = 0.0
    cam = pygame.surfarray.array3d(app.draw()).copy()
    app.opacity = 0.55
    blended = pygame.surfarray.array3d(app.draw())
    # ALIGN preview dest is letterboxed inside (12, 56, 504, 268)
    # surfarray is x,y so crop [x, y]
    a = cam[12:516, 56:324].astype(np.int16)
    b = blended[12:516, 56:324].astype(np.int16)
    assert float(np.mean(np.abs(a - b))) > 1.0
    # camera-only preview is not a blank pane
    assert float(a.mean()) > 4.0
