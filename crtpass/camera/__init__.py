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

    # Strategies may set this (seconds) to request a specific exposure length.
    exposure_override_s: float | None = None


def make_camera(name: str, cfg: dict, clock=None, display=None) -> Camera:
    name = name.lower()
    if name == "simulator":
        from .simulator import SimulatedCamera
        return SimulatedCamera(cfg, clock, display)
    if name == "picamera2":
        from .picamera2_backend import Picamera2Camera  # lazy: Pi only
        return Picamera2Camera(cfg, clock)
    raise ValueError(f"unknown camera backend {name!r}")
