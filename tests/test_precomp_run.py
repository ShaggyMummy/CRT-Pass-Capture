"""Pre-compensation, CALIB pattern hold, TONE reset, GRAD/BARS, and RUN present."""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from crtpass.config import load_config
from crtpass.display.crt_window import CrtFramePump
from crtpass.layout import Layout
from crtpass.marker import encode
from crtpass.patterns import render_pattern
from crtpass.precompensate import precompensate
from crtpass.manual_calib import ManualCalib
from crtpass.overscan import Overscan
from crtpass.ui.app import TouchApp, _init_pygame
from crtpass.ui.session import UiSession
from crtpass.ui import theme as T
from crtpass.verify import Verifier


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


def test_precompensation_warps_crt_and_leaves_overlay_and_camera(app):
    session = app.session
    session.show_pattern("grid")
    overlay = session.pattern.copy()
    session.grab_preview()
    camera = session.last_preview.copy()
    ideal = session.display.last_ideal.copy()
    session.manual_calib.nudge_curve("k1", 0.22)
    session.overscan = Overscan(left=12, right=8, top=6, bottom=4, rotation_deg=0.4)
    session.gamma = 1.4
    session.refresh_crt()
    assert np.allclose(session.pattern, overlay)
    assert np.allclose(session.pattern, ideal)
    session.grab_preview()
    # Camera buffer is whatever the sensor returned; the UI must not warp it.
    assert np.allclose(session.compensation_preview(session.last_preview), session.last_preview)
    shown = session.display.last_shown
    expected = precompensate(
        ideal, overscan=session.overscan, manual=session.manual_calib,
        black=session.black_level, white=session.white_level, contrast=session.contrast,
        lift=session.lift, gamma=session.gamma, gain=session.gain)
    assert shown.shape == expected.shape
    assert float(np.mean(np.abs(shown - expected))) < 1e-5
    assert float(np.mean(np.abs(shown - ideal))) > 1e-3
    assert camera.shape == session.last_preview.shape


def test_calib_tab_keeps_charuco(app):
    app.set_mode("ALIGN")
    app._do("pat:charuco")
    assert app.session.pattern_name == "charuco"
    app.set_mode("TONE")
    app.set_mode("CALIB")
    # TONE switches to the wedge; returning to CALIB must not invent a new pattern.
    held = app.session.pattern_name
    app.set_mode("ALIGN")
    app._do("pat:charuco")
    app.set_mode("CALIB")
    assert app.session.pattern_name == "charuco"
    assert held == "stepwedge"


def test_tone_center_value_resets_one_parameter(app):
    app.set_mode("TONE")
    app.session.gamma = 1.6
    app.session.black_level = 0.12
    labels = [b.label for b in app.tone.buttons]
    assert any(lab.startswith("GAM ") for lab in labels)
    app._do("tnreset:gamma")
    assert app.session.gamma == pytest.approx(1.0)
    assert app.session.black_level == pytest.approx(0.12)
    # center button sits between minus and plus
    centers = [b for b in app.tone.buttons if b.action == "tnreset:gamma"]
    minus = [b for b in app.tone.buttons if b.action == "tn:gamma:-0.05"]
    plus = [b for b in app.tone.buttons if b.action == "tn:gamma:0.05"]
    assert centers and minus and plus
    assert minus[0].rect.right <= centers[0].rect.left
    assert centers[0].rect.right <= plus[0].rect.left


def test_align_grad_and_full_width_bars(app):
    labels = [b.label for b in app.align.buttons]
    assert labels.index("GRAD") == labels.index("STAR") + 1
    assert labels.index("BARS") == labels.index("GRAD") + 1
    app._do("pat:ramp")
    assert app.session.pattern_name == "ramp"
    lay = Layout()
    bars = render_pattern("focusbars", lay.width, lay.height, lay)
    mid = bars[lay.height // 2]
    assert float(mid[0]) != float(mid[1]) or float(np.std(mid[:8])) > 0.2
    assert float(np.max(mid[:4])) > 0.5 or float(np.min(mid[:4])) < 0.5
    # vertical bars reach both edges of the active frame
    assert float(np.std(bars[lay.height // 2, :12])) > 0.2
    assert float(np.std(bars[lay.height // 2, -12:])) > 0.2
    # top band has several horizontal registration lines across the full width
    top = bars[: max(8, lay.height // 6)]
    row_means = top.mean(axis=1)
    assert int(np.sum(np.abs(np.diff(row_means)) > 0.2)) >= 3
    assert float(np.std(top[2, :])) < 0.05 or float(top[0].mean()) > 0.9


def test_verifier_reads_bw_marker_and_falls_back_when_pattern_matches():
    lay = Layout()
    screen = lay.compose(np.full((240, 320), 0.6, np.float32), encode("R", 0), (320, 240))
    verifier = Verifier(lay, None, True)
    ok = verifier.check(screen, "R", 0, expected=screen)
    assert ok.ok
    # washed-out marker still passes when the shown pattern matches
    washed = screen * 0.06
    washed_result = verifier.check(washed, "R", 0, expected=screen)
    assert washed_result.ok, washed_result.reason
    other = lay.compose(np.full((240, 320), 0.6, np.float32), encode("G", 0), (320, 240))
    stale = verifier.check(other, "R", 0, expected=screen)
    assert not stale.ok
    bad = verifier.check(np.zeros_like(screen), "R", 0, expected=screen)
    assert not bad.ok


class _Host:
    def __init__(self):
        self.frames = []
        self.threads = []
        self.pump = CrtFramePump(self._present)

    def present_crt(self, frame):
        self.pump.submit(frame)

    def pump_crt(self):
        self.pump.pump()

    def _present(self, frame):
        self.threads.append(threading.get_ident())
        self.frames.append(np.asarray(frame).copy())


def test_run_presents_composite_on_main_thread_and_stop_restores_pattern(tmp_path):
    host = _Host()
    cfg = _cfg(tmp_path)
    session = UiSession(cfg, sim=True, display_mode="labwc", headless=False,
                        input_path=None, crt_host=host)
    owner = threading.get_ident()
    try:
        session.show_pattern("grid")
        host.pump_crt()
        session.start_run()
        deadline = time.monotonic() + 40
        saw_pass = False
        while session._run_thread is not None and session._run_thread.is_alive():
            session.poll_run()
            if session.monitor.captures_done >= 3:
                saw_pass = True
                session.stop_run()
                break
            if time.monotonic() > deadline:
                break
            time.sleep(0.005)
        session.stop_run()
        deadline = time.monotonic() + 10
        while session._run_thread is not None and session._run_thread.is_alive() and time.monotonic() < deadline:
            session.poll_run()
            time.sleep(0.005)
        session.poll_run()
        assert saw_pass, session._run_error
        assert session.monitor.captures_done >= 3
        assert session.monitor.status in ("stopped", "done")
        assert host.threads
        assert all(tid == owner for tid in host.threads)
        before = host.frames[-1].copy()
        session.show_pattern("siemens")
        host.pump_crt()
        assert float(np.mean(np.abs(host.frames[-1] - before))) > 1e-3
    finally:
        session.close()
