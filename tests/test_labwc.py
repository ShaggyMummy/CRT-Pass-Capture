import os

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from crtpass.display.crt_window import DualWindowHost
from crtpass.display.labwc import CRT_TITLE, RC_XML, UI_TITLE, install_user_rc, write_rc_xml
from crtpass.display.routing import parse_wlr_randr
from crtpass.ui.app import run_ui
from crtpass.config import load_config


WLR_SAMPLE = """
Composite-1 "Curtis CRT"
  Position: 0,0
  720x480@59.940 Hz (current)
DSI-1 "Official 7 inch"
  Position: 720,0
  800x480@60.030 Hz (current)
"""


def test_rc_xml_routes_both_outputs():
    assert "CRT-Pass Composite-1" in RC_XML
    assert "CRT-Pass DSI-1" in RC_XML
    assert 'output="Composite-1"' in RC_XML
    assert 'output="DSI-1"' in RC_XML
    assert "MoveToOutput" in RC_XML
    assert "SetFullscreen" not in RC_XML
    assert "ToggleFullscreen" not in RC_XML
    assert "squeekboard" in RC_XML
    assert 'mapToOutput="DSI-1"' in RC_XML


def test_write_and_install_rc(tmp_path):
    written = write_rc_xml(tmp_path / "labwc-rc.xml")
    assert written.exists()
    dest = tmp_path / "rc.xml"
    installed = install_user_rc(dest)
    assert installed == dest and dest.exists()
    # second install must not clobber the existing file
    dest.write_text("keep-me")
    sidecar = install_user_rc(dest)
    assert sidecar.name == "crtpass-rc.xml"
    assert dest.read_text() == "keep-me"


def test_dual_window_host_presents_under_dummy():
    pygame.init()
    pygame.display.init()
    host = DualWindowHost((720, 480), (800, 480))
    try:
        assert host.crt.title == CRT_TITLE
        assert host.ui.title == UI_TITLE
        host.present_crt(np.linspace(0, 1, 720 * 480, dtype=np.float32).reshape(480, 720))
        surf = pygame.Surface((800, 480))
        surf.fill((12, 14, 16))
        host.present_ui(surf)
    finally:
        host.close()
        pygame.quit()


def test_labwc_sim_headless_still_renders(tmp_path):
    cfg = load_config(None, {
        "backend": {"display": "simulator", "camera": "simulator"},
        "paths": {"work": str(tmp_path / "work"),
                  "calibration": str(tmp_path / "cal.npz")},
    })
    # --sim --headless must not require Wayland outputs
    assert run_ui(cfg, sim=True, display="labwc", headless=True, frames=1) == 0


def test_parse_outputs_for_labwc_indices():
    outs = parse_wlr_randr(WLR_SAMPLE)
    assert [o.name for o in outs] == ["Composite-1", "DSI-1"]
