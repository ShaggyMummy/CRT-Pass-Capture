"""CRT output window used by the touchscreen UI (labwc / windowed / dummy).

The capture pipeline still talks to a Display that accepts float32 grayscale
frames. This backend blits those frames into a pygame window placed on
Composite-1 (or a small desktop preview when running windowed).
"""
from __future__ import annotations

import logging

import numpy as np

from . import Display

log = logging.getLogger(__name__)


class CrtWindowDisplay(Display):
    def __init__(self, width: int, height: int, position: tuple[int, int] = (0, 0),
                 fullscreen: bool = False, caption: str = "CRT Composite-1"):
        import pygame
        self._pg = pygame
        self.width = int(width)
        self.height = int(height)
        flags = pygame.NOFRAME
        if fullscreen:
            flags |= pygame.FULLSCREEN
        pygame.display.set_caption(caption)
        try:
            self._screen = pygame.display.set_mode((self.width, self.height), flags,
                                                   vsync=0)
        except TypeError:
            self._screen = pygame.display.set_mode((self.width, self.height), flags)
        os_pos = f"{int(position[0])},{int(position[1])}"
        try:
            import os
            os.environ["SDL_VIDEO_WINDOW_POS"] = os_pos
        except Exception:
            pass
        self.history_frame = np.zeros((self.height, self.width), np.float32)

    def show(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width):
            raise ValueError(f"display frame shape {frame.shape} != {(self.height, self.width)}")
        self.history_frame = frame.astype(np.float32)
        g = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        rgb = np.repeat(g[:, :, None], 3, axis=2)
        surf = self._pg.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        self._screen.blit(surf, (0, 0))
        self._pg.display.flip()

    def close(self) -> None:
        # The UI owns pygame lifetime; do not quit the whole library here.
        pass


class MemoryDisplay(Display):
    """Headless CRT stand-in: keeps the last shown frame, no window."""

    def __init__(self, width: int, height: int, clock=None):
        self.width = int(width)
        self.height = int(height)
        self.clock = clock
        self.history_frame = np.zeros((self.height, self.width), np.float32)
        self.shows = 0
        # SimulatedCamera expects state_at when the camera backend is the simulator
        t0 = clock.now() if clock is not None else 0.0
        self.history: list[tuple[float, np.ndarray]] = [(t0, self.history_frame.copy())]

    def show(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width):
            raise ValueError(f"display frame shape {frame.shape} != {(self.height, self.width)}")
        t = self.clock.now() if self.clock is not None else 0.0
        self.history_frame = frame.astype(np.float32).copy()
        self.history.append((t, self.history_frame))
        del self.history[:-4]
        self.shows += 1

    def state_at(self, t: float):
        idx = 0
        for i, (ts, _) in enumerate(self.history):
            if ts <= t:
                idx = i
        ts, cur = self.history[idx]
        prev = self.history[idx - 1][1] if idx > 0 else None
        return cur, prev, t - ts
