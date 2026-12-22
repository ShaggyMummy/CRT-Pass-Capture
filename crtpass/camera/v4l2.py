"""Minimal V4L2 / OpenCV camera fallback for live preview on the Pi.

Used when ``backend.camera`` is ``v4l2``, or as a last resort if Picamera2
cannot produce a preview frame. Captures are converted to grayscale float32
in [0, 1] and released immediately so the Pi 3B+ does not hold a queue of
full-resolution frames.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from ..mono import to_mono
from ..strategy import Capture
from . import Camera

log = logging.getLogger(__name__)


class V4L2Camera(Camera):
    def __init__(self, cfg: dict, clock=None):
        self.clock = clock
        self.width = int(cfg.get("width", 640))
        self.height = int(cfg.get("height", 480))
        device = cfg.get("v4l2_device", 0)
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open V4L2 camera {device!r}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.exposure_s = float(cfg.get("exposure_us", 8000)) / 1e6
        self.analogue_gain = float(cfg.get("analogue_gain", 1.0))
        self.mono_method = str(cfg.get("mono", "LUMA"))
        self.counter = 0
        self._apply_v4l2_controls()

    def _apply_v4l2_controls(self) -> None:
        if self.cap is None:
            return
        try:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # manual on many UVC cams
            self.cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure_s))
            self.cap.set(cv2.CAP_PROP_GAIN, float(self.analogue_gain))
        except Exception:
            pass

    def set_exposure_s(self, seconds: float) -> None:
        self.exposure_s = float(seconds)
        self.exposure_override_s = float(seconds)
        self._apply_v4l2_controls()

    def set_analogue_gain(self, gain: float) -> None:
        self.analogue_gain = float(max(0.1, gain))
        self._apply_v4l2_controls()

    def _read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        if frame.ndim == 3:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = to_mono(rgb, self.mono_method)
        else:
            img = to_mono(frame, self.mono_method)
        if self.analogue_gain and self.analogue_gain != 1.0:
            img = np.clip(img * float(self.analogue_gain), 0.0, 1.0)
        return img

    def capture(self) -> Capture | None:
        img = self._read()
        if img is None:
            return None
        self.counter += 1
        ts = None
        if self.clock is not None:
            ts = int(self.clock.now() * 1e9)
        return Capture(img, timestamp_ns=ts, meta={"capture_index": self.counter, "backend": "v4l2"})

    def preview(self):
        return self.capture()

    def preview_main(self):
        return self.capture()

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
