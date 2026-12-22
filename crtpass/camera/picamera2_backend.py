"""Picamera2 CSI camera backend (UNTESTED ON HARDWARE).

Target: Raspberry Pi 3B+ (1 GB RAM) + Raspberry Pi HQ Camera (IMX477, rolling
shutter, 12-bit RAW, long exposures up to minutes).

Locks exposure, gain, white balance and focus so every pass is comparable, and
reports the SensorTimestamp from each request's metadata. The strategy uses
``exposure_start_s`` to reject frames exposed before the pass had settled.

Frame-stepped mode: the strategy sets ``exposure_override_s`` (default 4 NTSC
fields = 66.7 ms). The frame duration is set to the exposure plus a readout
margin so each request is one full long exposure.

Memory (Pi 3B+): captures are processed one at a time and the request is
released immediately; ``buffer_count`` defaults to 2; ``width``/``height`` set
the output size (downscale in the ISP); ``sensor_mode`` can pick a binned
sensor mode such as 2028x1520 to cut memory and readout time.

Optional RAW: with ``save_raw_dng: true`` a RAW stream is configured and each
capture is also saved as DNG (before verification, so rejected captures are
saved too; file names carry a counter). Processing still uses the main stream.

Notes to verify on the Pi:
  * LensPosition only exists on AF modules; the HQ Camera has a manual C/CS
    lens, so focus is set on the lens itself.
  * SensorTimestamp is the start of exposure of the first row on most sensors,
    in ns on the monotonic clock.
  * Whether ExposureTime can be changed per request without a few frames of delay.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..strategy import Capture
from . import Camera

log = logging.getLogger(__name__)


def _to_gray(arr: np.ndarray) -> np.ndarray:
    """Convert a Picamera2 main-stream array to grayscale float32 in [0, 1]."""
    a = np.asarray(arr)
    if a.ndim == 2:
        g = a.astype(np.float32)
    elif a.ndim == 3:
        g = a[..., :3].astype(np.float32).mean(axis=2)
    else:
        raise ValueError(f"unexpected camera array shape {a.shape}")
    if g.size and float(np.max(g)) > 1.5:
        g = g / 255.0
    return np.clip(g, 0.0, 1.0).astype(np.float32)


class Picamera2Camera(Camera):
    def __init__(self, cfg: dict, clock):
        from picamera2 import Picamera2  # lazy import: only present on Pi OS

        self.clock = clock
        self.exposure_s = float(cfg.get("exposure_us", 8000)) / 1e6
        self.exposure_override_s = None
        self.analogue_gain = float(cfg.get("analogue_gain", 1.0))
        self._preview_mode = False
        self.save_raw = bool(cfg.get("save_raw_dng", False))
        self.raw_dir = Path(cfg.get("raw_dir", "work/raw"))
        self.counter = 0
        self.cam = Picamera2()
        size = (int(cfg.get("width", 2028)), int(cfg.get("height", 1520)))
        kwargs = {"main": {"format": "RGB888", "size": size},
                  "buffer_count": int(cfg.get("buffer_count", 2))}
        if cfg.get("sensor_mode"):
            kwargs["sensor"] = dict(cfg["sensor_mode"])
        if self.save_raw:
            kwargs["raw"] = {}
            self.raw_dir.mkdir(parents=True, exist_ok=True)
        # still configuration suits long, frame-stepped exposures
        config = self.cam.create_still_configuration(**kwargs)
        self.cam.configure(config)
        controls = {
            "AeEnable": False,
            "AwbEnable": False,
            "AnalogueGain": float(cfg.get("analogue_gain", 1.0)),
            "ColourGains": tuple(cfg.get("colour_gains", [1.0, 1.0])),
            "NoiseReductionMode": 0,
        }
        if "LensPosition" in getattr(self.cam, "camera_controls", {}):
            controls["AfMode"] = 0  # manual
            controls["LensPosition"] = float(cfg.get("lens_position", 0.0))
        self.cam.set_controls(controls)
        self._applied_exposure_us = None
        self._apply_exposure()
        self.cam.start()
        for _ in range(3):  # let the locked controls take effect
            self.cam.capture_request().release()

    def set_exposure_s(self, seconds: float) -> None:
        self.exposure_s = float(seconds)
        self.exposure_override_s = float(seconds)
        self._apply_exposure()

    def set_analogue_gain(self, gain: float) -> None:
        self.analogue_gain = float(max(0.1, gain))
        self.cam.set_controls({"AnalogueGain": self.analogue_gain})

    def preview(self):
        """One live-view frame. Uses the same locked still path; the UI downscales."""
        return self.capture()

    def _apply_exposure(self) -> None:
        expo_us = int(round((self.exposure_override_s or self.exposure_s) * 1e6))
        if expo_us != self._applied_exposure_us:
            fd = expo_us + 40_000  # readout margin
            self.cam.set_controls({"ExposureTime": expo_us, "FrameDurationLimits": (fd, fd)})
            self._applied_exposure_us = expo_us

    def capture(self) -> Capture | None:
        self._apply_exposure()
        req = self.cam.capture_request()  # waits for the next completed frame
        try:
            arr = req.make_array("main")
            md = req.get_metadata()
            self.counter += 1
            if self.save_raw:
                try:
                    req.save_dng(str(self.raw_dir / f"capture_{self.counter:07d}.dng"))
                except Exception as e:  # RAW is optional; never fail the job for it
                    log.warning("DNG save failed: %s", e)
        finally:
            req.release()
        gray = _to_gray(arr)
        del arr
        ts = md.get("SensorTimestamp")
        meta = {"ExposureTime": md.get("ExposureTime"), "capture_index": self.counter}
        if ts is not None:
            meta["exposure_start_s"] = ts / 1e9
        return Capture(gray, timestamp_ns=ts, meta=meta)

    def close(self) -> None:
        self.cam.stop()
        self.cam.close()
