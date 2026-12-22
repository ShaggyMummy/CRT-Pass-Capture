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
import threading
from pathlib import Path

import numpy as np

from ..mono import needs_color_preview, to_mono
from ..strategy import Capture
from . import Camera

log = logging.getLogger(__name__)


def _to_gray(arr: np.ndarray, method: str = "LUMA") -> np.ndarray:
    """Convert a Picamera2 array to grayscale float32 in [0, 1]."""
    return to_mono(arr, method)


class Picamera2Camera(Camera):
    def __init__(self, cfg: dict, clock):
        from picamera2 import Picamera2  # lazy import: only present on Pi OS

        self.clock = clock
        self.exposure_s = float(cfg.get("exposure_us", 8000)) / 1e6
        self.exposure_override_s = None
        self.analogue_gain = float(cfg.get("analogue_gain", 1.0))
        self._preview_mode = False
        self.mono_method = str(cfg.get("mono", "LUMA"))
        self.save_raw = bool(cfg.get("save_raw_dng", False))
        self.raw_dir = Path(cfg.get("raw_dir", "work/raw"))
        self.counter = 0
        self.cam = Picamera2()
        self._main_size = (int(cfg.get("width", 2028)), int(cfg.get("height", 1520)))
        lores = cfg.get("preview_lores") or (640, 480)
        self._lores_request = (int(lores[0]), int(lores[1]))
        self._lores_size = self._lores_for(self._main_size)
        self._use_lores = self._lores_size is not None
        self._sensor_mode = dict(cfg["sensor_mode"]) if cfg.get("sensor_mode") else None
        self._buffer_count = int(cfg.get("buffer_count", 2))
        self._cam_lock = threading.RLock()
        self.fps = float(cfg.get("fps", 30.0))
        if self.save_raw:
            self.raw_dir.mkdir(parents=True, exist_ok=True)
        # start in live-preview mode: full main stream plus a cheap lores Y plane
        self._configure_preview()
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
        self._controls = controls
        self.cam.set_controls(controls)
        self._applied_exposure_us = None
        self._apply_exposure()
        self.cam.start()
        for _ in range(3):  # let the locked controls take effect
            self.cam.capture_request().release()

    @staticmethod
    def _even(n: int) -> int:
        n = int(n)
        return n if n % 2 == 0 else max(2, n - 1)

    def _lores_for(self, main_size: tuple[int, int]) -> tuple[int, int] | None:
        """YUV420 lores must be even and no larger than the main stream."""
        mw, mh = int(main_size[0]), int(main_size[1])
        lw, lh = self._lores_request
        lw, lh = min(lw, mw), min(lh, mh)
        lw, lh = self._even(lw), self._even(lh)
        if lw < 2 or lh < 2:
            return None
        # If lores would match main, read the main stream instead of a second plane.
        if lw >= mw and lh >= mh:
            return None
        return (lw, lh)

    def _configure_preview(self) -> None:
        self._lores_size = self._lores_for(self._main_size)
        self._use_lores = self._lores_size is not None
        kwargs = {"main": {"format": "RGB888", "size": self._main_size},
                  "buffer_count": self._buffer_count}
        if self._use_lores:
            kwargs["lores"] = {"format": "YUV420", "size": self._lores_size}
        if self._sensor_mode:
            kwargs["sensor"] = self._sensor_mode
        self.cam.configure(self.cam.create_video_configuration(**kwargs))
        self._preview_mode = True

    def _configure_still(self) -> None:
        kwargs = {"main": {"format": "RGB888", "size": self._main_size},
                  "buffer_count": self._buffer_count}
        if self._sensor_mode:
            kwargs["sensor"] = self._sensor_mode
        if self.save_raw:
            kwargs["raw"] = {}
        self.cam.configure(self.cam.create_still_configuration(**kwargs))
        self._preview_mode = False

    def enter_preview(self) -> None:
        with self._cam_lock:
            if self._preview_mode:
                return
            self.cam.stop()
            self._configure_preview()
            if getattr(self, "_controls", None):
                self.cam.set_controls(self._controls)
            self._applied_exposure_us = None
            self._apply_exposure()
            self.cam.start()

    def enter_still(self) -> None:
        with self._cam_lock:
            if not self._preview_mode:
                return
            self.cam.stop()
            self._configure_still()
            if getattr(self, "_controls", None):
                self.cam.set_controls(self._controls)
            self._applied_exposure_us = None
            self._apply_exposure()
            self.cam.start()

    def set_exposure_s(self, seconds: float) -> None:
        self.exposure_s = float(seconds)
        self.exposure_override_s = float(seconds)
        self._apply_exposure()

    def set_analogue_gain(self, gain: float) -> None:
        self.analogue_gain = float(max(0.1, gain))
        self.cam.set_controls({"AnalogueGain": self.analogue_gain})

    def apply_ui_settings(self, settings) -> None:
        """Apply CAMERA-tab controls. Resolution changes reconfigure the streams."""
        with self._cam_lock:
            prev_size = tuple(self._main_size)
            prev_lores = self._lores_size
            prev_preview = self._preview_mode
            prev_fps = self.fps
            self.mono_method = str(getattr(settings, "mono", self.mono_method))
            size = (self._even(int(settings.width)), self._even(int(settings.height)))
            reconfig = size != tuple(self._main_size)
            try:
                if reconfig:
                    self.cam.stop()
                    self._main_size = size
                    if prev_preview:
                        self._configure_preview()
                    else:
                        self._configure_still()
                    self.cam.start()
                controls = {
                    "AeEnable": bool(settings.ae_auto),
                    "AwbEnable": bool(settings.awb_auto),
                    "AnalogueGain": float(settings.analogue_gain),
                }
                if not settings.ae_auto:
                    controls["ExposureTime"] = int(round(float(settings.exposure_s) * 1e6))
                fps = float(getattr(settings, "fps", self.fps) or self.fps)
                if fps > 0:
                    frame_us = int(round(1e6 / fps))
                    controls["FrameDurationLimits"] = (frame_us, frame_us)
                    self.fps = fps
                for key, attr in (("Contrast", "contrast"), ("Sharpness", "sharpness"),
                                  ("ExposureValue", "ev")):
                    if key in getattr(self.cam, "camera_controls", {}):
                        controls[key] = float(getattr(settings, attr))
                self.cam.set_controls(controls)
                self.analogue_gain = float(settings.analogue_gain)
                self.exposure_s = float(settings.exposure_s)
                self.exposure_override_s = None if settings.ae_auto else float(settings.exposure_s)
                self._applied_exposure_us = None
            except Exception:
                log.exception("picamera2 rejected camera mode %s; reverting to %s", size, prev_size)
                try:
                    self.cam.stop()
                except Exception:
                    pass
                self._main_size = prev_size
                self._lores_size = prev_lores
                self.fps = prev_fps
                if prev_preview:
                    self._configure_preview()
                else:
                    self._configure_still()
                self.cam.start()
                raise

    def preview_main(self):
        """Exact main-stream capture for the CAMERA tab, using the selected mono mode."""
        if not self._preview_mode:
            self.enter_preview()
        with self._cam_lock:
            req = self.cam.capture_request()
            try:
                md = req.get_metadata()
                arr = req.make_array("main")
                gray = _to_gray(arr, self.mono_method)
            finally:
                req.release()
        ts = md.get("SensorTimestamp")
        meta = {"preview": True, "main": True, "lores": False, "mono": self.mono_method}
        if ts is not None:
            meta["exposure_start_s"] = ts / 1e9
        return Capture(gray, timestamp_ns=ts, meta=meta)

    def preview(self):
        """Live view: Y plane for LUMA, main RGB when a channel/AVG method is selected."""
        if not self._preview_mode:
            self.enter_preview()
        with self._cam_lock:
            req = self.cam.capture_request()
            try:
                md = req.get_metadata()
                use_lores = (self._use_lores and self._lores_size is not None
                             and not needs_color_preview(self.mono_method))
                if use_lores:
                    arr = req.make_array("lores")
                    h, w = self._lores_size[1], self._lores_size[0]
                    gray = _to_gray(np.asarray(arr)[:h, :w], "LUMA")
                else:
                    arr = req.make_array("main")
                    gray = _to_gray(arr, self.mono_method)
            finally:
                req.release()
        ts = md.get("SensorTimestamp")
        meta = {"preview": True, "lores": bool(self._use_lores and not needs_color_preview(self.mono_method)),
                "mono": self.mono_method}
        if ts is not None:
            meta["exposure_start_s"] = ts / 1e9
        return Capture(gray, timestamp_ns=ts, meta=meta)

    def _apply_exposure(self) -> None:
        expo_us = int(round((self.exposure_override_s or self.exposure_s) * 1e6))
        if expo_us != self._applied_exposure_us:
            fd = expo_us + 40_000  # readout margin
            self.cam.set_controls({"ExposureTime": expo_us, "FrameDurationLimits": (fd, fd)})
            self._applied_exposure_us = expo_us

    def capture(self) -> Capture | None:
        if self._preview_mode:
            self.enter_still()
        with self._cam_lock:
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
        gray = _to_gray(arr, self.mono_method)
        del arr
        ts = md.get("SensorTimestamp")
        meta = {"ExposureTime": md.get("ExposureTime"), "capture_index": self.counter}
        if ts is not None:
            meta["exposure_start_s"] = ts / 1e9
        return Capture(gray, timestamp_ns=ts, meta=meta)

    def close(self) -> None:
        with self._cam_lock:
            self.cam.stop()
            self.cam.close()
