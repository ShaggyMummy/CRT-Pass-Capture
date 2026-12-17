"""Display backends. Hardware backends are imported lazily."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Display(ABC):
    """Shows a float32 grayscale frame in [0, 1] at the display resolution."""

    width: int
    height: int

    @abstractmethod
    def show(self, frame: np.ndarray) -> None: ...

    def close(self) -> None:
        pass


def make_display(name: str, cfg: dict, clock=None) -> Display:
    name = name.lower()
    if name == "simulator":
        from .simulator import SimulatedDisplay
        return SimulatedDisplay(cfg, clock)
    if name in ("kms", "framebuffer", "pi"):
        from .kms import KmsDisplay  # lazy: needs pygame / a Pi framebuffer
        return KmsDisplay(cfg)
    raise ValueError(f"unknown display backend {name!r}")
