"""Simulated CRT: records what is on screen and when it changed.

The matching SimulatedCamera reads this state to render what a camera would see.
A short history is kept so the camera can model phosphor persistence / pipeline
latency (a capture taken soon after a change still shows part of the old frame).
"""
from __future__ import annotations

import numpy as np

from . import Display


class SimulatedDisplay(Display):
    def __init__(self, cfg: dict, clock):
        self.width = int(cfg.get("width", 720))
        self.height = int(cfg.get("height", 480))
        self.clock = clock
        # history of (time_shown, frame), newest last
        self.history: list[tuple[float, np.ndarray]] = [(clock.now(), np.zeros((self.height, self.width), np.float32))]
        self.shows = 0

    def show(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width):
            raise ValueError(f"display frame shape {frame.shape} != {(self.height, self.width)}")
        self.history.append((self.clock.now(), frame.astype(np.float32).copy()))
        del self.history[:-4]
        self.shows += 1

    def state_at(self, t: float) -> tuple[np.ndarray, np.ndarray | None, float]:
        """Return (current frame, previous frame or None, seconds since the change) at time t."""
        idx = 0
        for i, (ts, _) in enumerate(self.history):
            if ts <= t:
                idx = i
        ts, cur = self.history[idx]
        prev = self.history[idx - 1][1] if idx > 0 else None
        return cur, prev, t - ts
