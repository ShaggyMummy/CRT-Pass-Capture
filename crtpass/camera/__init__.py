"""Camera backends. Hardware backends are imported lazily."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..strategy import Capture


class Camera(ABC):
    """Returns grayscale float32 captures in [0, 1] (or None for a dropped frame)."""

    @abstractmethod
    def capture(self) -> Capture | None: ...

    def close(self) -> None:
        pass

    def preview(self):
        """Live view frame. Default: a normal capture (backends may override)."""
        return self.capture()

    def preview_main(self):
        """Full main-stream frame for the CAMERA tab. Default: same as capture."""
        return self.capture()

    def set_exposure_s(self, seconds: float) -> None:
        self.exposure_s = float(seconds)
        self.exposure_override_s = float(seconds)

    def set_analogue_gain(self, gain: float) -> None:
        self.analogue_gain = float(gain)

    # Strategies may set this (seconds) to request a specific exposure length.
    exposure_override_s: float | None = None
    exposure_s: float = 0.008
    analogue_gain: float = 1.0


def make_camera(name: str, cfg: dict, clock=None, display=None) -> Camera:
    name = name.lower()
    if name == "simulator":
        from .simulator import SimulatedCamera
        return SimulatedCamera(cfg, clock, display)
    if name == "picamera2":
        from .picamera2_backend import Picamera2Camera  # lazy: Pi only
        return Picamera2Camera(cfg, clock)
    if name in ("v4l2", "opencv"):
        from .v4l2 import V4L2Camera
        return V4L2Camera(cfg, clock)
    raise ValueError(f"unknown camera backend {name!r}")
