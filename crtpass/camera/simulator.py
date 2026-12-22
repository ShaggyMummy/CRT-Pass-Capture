"""Simulated CSI camera looking at the simulated CRT.

Rendering chain (all configurable):
  1. what the CRT emits: current frame, blended with the previous one for
     ``persistence_s`` after a change (phosphor decay / scan-out latency)
  2. phosphor gamma: light = signal ** gamma
  3. perspective warp (keystone) into the camera image, on a dark surround
  4. lens blur (gaussian)
  5. sensor noise (gaussian)
  6. optional stale frames (a buffered copy of the previously displayed pass)
     and dropped frames, on a schedule, to test verification

The camera runs free at ``fps`` like a real sensor in video mode: each capture
returns the next frame, and time advances to that frame's readout.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..strategy import Capture
from . import Camera


class SimulatedCamera(Camera):
    def __init__(self, cfg: dict, clock, display):
        self.clock = clock
        self.display = display
        self.width = int(cfg.get("width", 960))
        self.height = int(cfg.get("height", 720))
        self.fps = float(cfg.get("fps", 60.0))
        self.period = 1.0 / self.fps
        self.exposure_s = float(cfg.get("exposure_us", 8000)) / 1e6
        self.analogue_gain = float(cfg.get("analogue_gain", 1.0))
        self.mono_method = str(cfg.get("mono", "LUMA"))
        self.contrast = float(cfg.get("contrast", 1.0))
        self.blur_sigma = float(cfg.get("blur_sigma", 1.0))
        self.gamma = float(cfg.get("phosphor_gamma", 2.2))
        self.noise_sigma = float(cfg.get("noise_sigma", 0.003))
        self.keystone = float(cfg.get("keystone", 0.04))
        self.persistence_s = float(cfg.get("persistence_s", 0.0))
        self.surround = float(cfg.get("surround", 0.02))
        self.stale_every = int(cfg.get("stale_every", 0))
        self.stale_frames = set(int(i) for i in cfg.get("stale_frames", []) or [])
        self.drop_every = int(cfg.get("drop_every", 0))
        self.rng = np.random.default_rng(int(cfg.get("seed", 1)))
        self.frame_no = 0          # sensor frame counter
        self.capture_no = 0        # capture() calls, used by fault schedules
        self._next_ready = clock.now() + self.period
        self.stale_injected = 0
        self.dropped_injected = 0
        self.H_display_to_cam = self._build_homography(display.width, display.height)

    def _build_homography(self, dw: int, dh: int) -> np.ndarray:
        W, H, k = self.width, self.height, self.keystone
        mx, my = 0.07 * W, 0.07 * H
        src = np.float32([[0, 0], [dw, 0], [dw, dh], [0, dh]])
        dst = np.float32([
            [mx + k * W, my],
            [W - mx, my + 0.5 * k * H],
            [W - mx - 0.6 * k * W, H - my],
            [mx, H - my - 0.3 * k * H],
        ])
        return cv2.getPerspectiveTransform(src, dst)

    @property
    def current_exposure_s(self) -> float:
        return float(self.exposure_override_s or self.exposure_s)

    def render(self, t_start: float, force_prev: bool = False) -> np.ndarray:
        """Render what the sensor integrates for an exposure starting at t_start.

        force_prev: render the previously displayed frame instead (stale buffer).
        """
        # Integrate over the exposure: average a few samples across the exposure
        # window, so a long exposure that overlaps a pass change records a blend.
        expo = self.current_exposure_s
        n_samples = 1 if expo <= self.period else 8
        acc = None
        for k in range(n_samples):
            t = t_start + expo * (k + 0.5) / n_samples
            cur, prev, age = self.display.state_at(t)
            if force_prev and prev is not None:
                cur, prev = prev, None
            s_ = cur
            if prev is not None and self.persistence_s > 0 and age < self.persistence_s:
                a = max(age, 0.0) / self.persistence_s  # 0 = all old, 1 = all new
                s_ = a * cur + (1 - a) * prev
            acc = s_ if acc is None else acc + s_
        img = acc / n_samples
        light = np.clip(img, 0, 1) ** self.gamma
        cam = cv2.warpPerspective(light, self.H_display_to_cam, (self.width, self.height),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=self.surround ** self.gamma)
        if self.blur_sigma > 0:
            cam = cv2.GaussianBlur(cam, (0, 0), self.blur_sigma)
        if self.analogue_gain and self.analogue_gain != 1.0:
            cam = cam * float(self.analogue_gain)
        if self.noise_sigma > 0:
            cam = cam + self.rng.normal(0, self.noise_sigma, cam.shape).astype(np.float32)
        if self.contrast and self.contrast != 1.0:
            cam = (cam - 0.5) * float(self.contrast) + 0.5
        return np.clip(cam, 0, 1).astype(np.float32)

    def preview(self):
        """Render the current CRT state without advancing the capture schedule."""
        from ..strategy import Capture
        img = self.render(self.clock.now())
        # fast-decimate to a 4:3 preview so the UI thread never blends full frames
        import cv2
        small = cv2.resize(img, (480, 360), interpolation=cv2.INTER_AREA)
        return Capture(small, timestamp_ns=int(self.clock.now() * 1e9),
                       meta={"preview": True, "main": False, "exposure_s": self.current_exposure_s})

    def preview_main(self):
        """Full simulated capture at the configured camera resolution."""
        from ..strategy import Capture
        img = self.render(self.clock.now())
        return Capture(img, timestamp_ns=int(self.clock.now() * 1e9),
                       meta={"preview": True, "main": True, "exposure_s": self.current_exposure_s})

    def set_exposure_s(self, seconds: float) -> None:
        self.exposure_s = float(seconds)
        self.exposure_override_s = float(seconds)

    def set_analogue_gain(self, gain: float) -> None:
        self.analogue_gain = float(max(0.1, gain))

    def apply_ui_settings(self, settings) -> None:
        """Simulator accepts resolution / fps / mono changes without hardware."""
        self.mono_method = str(getattr(settings, "mono", self.mono_method))
        self.contrast = float(getattr(settings, "contrast", self.contrast))
        w, h = int(settings.width), int(settings.height)
        if (w, h) != (self.width, self.height) and w >= 160 and h >= 120:
            self.width, self.height = w, h
            self.H_display_to_cam = self._build_homography(self.display.width, self.display.height)
        fps = float(getattr(settings, "fps", self.fps) or self.fps)
        if fps > 0:
            self.fps = fps
            self.period = 1.0 / self.fps
        if not getattr(settings, "ae_auto", False):
            self.set_exposure_s(float(settings.exposure_s))
        self.set_analogue_gain(float(settings.analogue_gain))

    def capture(self) -> Capture | None:
        # wait for the next sensor frame to be ready
        # a long exposure cannot finish sooner than the exposure length
        expo = self.current_exposure_s
        self._next_ready = max(self._next_ready, self.clock.now() + expo)
        self.clock.advance_to(self._next_ready)
        t_ready = self._next_ready
        self._next_ready += max(self.period, expo)
        t_start = t_ready - expo
        self.frame_no += 1
        self.capture_no += 1
        n = self.capture_no

        if self.drop_every and n % self.drop_every == 0:
            self.dropped_injected += 1
            return None

        # A stale/duplicated buffer holds the frame from before the last screen
        # change, i.e. the previous pass: exactly the mislabel we must detect.
        stale = bool((self.stale_every and n % self.stale_every == 0) or (n in self.stale_frames))
        img = self.render(t_start, force_prev=stale)
        if stale:
            self.stale_injected += 1
        return Capture(img, timestamp_ns=int(t_start * 1e9),
                       meta={"exposure_start_s": t_start, "exposure_s": expo, "sensor_frame": self.frame_no,
                             "stale": bool(stale)})
