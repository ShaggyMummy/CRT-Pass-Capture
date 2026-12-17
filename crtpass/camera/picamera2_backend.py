"""Picamera2 CSI camera backend (UNTESTED ON HARDWARE).

Locks exposure, gain, white balance and focus so every pass is comparable, and
reports the SensorTimestamp from each request's metadata. The strategy uses
``exposure_start_s`` to reject frames exposed before the pass had settled.

Notes to verify on the Pi:
  * LensPosition only exists on AF modules (e.g. Camera Module 3); it is only
    set when the control is advertised.
  * SensorTimestamp is the time of the first row's start of exposure on most
    sensors, in nanoseconds on the same clock as time.monotonic().
  * Raw formats (e.g. R8 / R16 for a mono sensor) would avoid debayer; v0 uses
    the processed "main" stream converted to luma.
"""
from __future__ import annotations

import logging

import numpy as np

from ..strategy import Capture
from . import Camera

log = logging.getLogger(__name__)


class Picamera2Camera(Camera):
    def __init__(self, cfg: dict, clock):
        from picamera2 import Picamera2  # lazy import: only present on Pi OS

        self.clock = clock
        self.exposure_s = float(cfg.get("exposure_us", 8000)) / 1e6
        self.cam = Picamera2()
        size = (int(cfg.get("width", 1456)), int(cfg.get("height", 1088)))
        config = self.cam.create_video_configuration(main={"format": "RGB888", "size": size},
                                                    buffer_count=6)
        self.cam.configure(config)
        controls = {
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": int(cfg.get("exposure_us", 8000)),
            "AnalogueGain": float(cfg.get("analogue_gain", 1.0)),
            "ColourGains": tuple(cfg.get("colour_gains", [1.0, 1.0])),
            "NoiseReductionMode": 0,
        }
        if cfg.get("fps"):
            fd = int(1e6 / float(cfg["fps"]))
            controls["FrameDurationLimits"] = (fd, fd)
        if "LensPosition" in getattr(self.cam, "camera_controls", {}):
            controls["AfMode"] = 0  # manual
            controls["LensPosition"] = float(cfg.get("lens_position", 0.0))
        self.cam.set_controls(controls)
        self.cam.start()
        # let the locked controls take effect
        for _ in range(5):
            self.cam.capture_request().release()

    def capture(self) -> Capture | None:
        req = self.cam.capture_request()
        try:
            arr = req.make_array("main")
            md = req.get_metadata()
        finally:
            req.release()
        # RGB888 in picamera2 is BGR in memory; luma weights are symmetric enough for v0
        gray = arr[..., :3].astype(np.float32).mean(axis=2) / 255.0
        ts = md.get("SensorTimestamp")
        meta = dict(md)
        if ts is not None:
            meta["exposure_start_s"] = ts / 1e9
        return Capture(gray, timestamp_ns=ts, meta=meta)

    def close(self) -> None:
        self.cam.stop()
        self.cam.close()
