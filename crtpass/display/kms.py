"""Display backend for the Pi composite output (UNTESTED ON HARDWARE).

Two modes, chosen by ``display.driver``:
  * ``pygame``: fullscreen pygame window. With SDL_VIDEODRIVER=kmsdrm this draws
    straight to the KMS plane, which works from the console without a desktop.
  * ``fbdev``: write grayscale frames directly to a framebuffer device such as
    /dev/fb0 (16 bpp RGB565 or 32 bpp assumed from the stride). Untested.

The composite connector must be enabled first (see README, Pi setup).
"""
from __future__ import annotations

import logging
import os

import numpy as np

from . import Display

log = logging.getLogger(__name__)


class KmsDisplay(Display):
    def __init__(self, cfg: dict):
        self.width = int(cfg.get("width", 720))
        self.height = int(cfg.get("height", 480))
        self.driver = cfg.get("driver", "pygame")
        self._pg = None
        self._fb = None
        if self.driver == "pygame":
            if cfg.get("sdl_driver"):
                os.environ.setdefault("SDL_VIDEODRIVER", cfg["sdl_driver"])
            import pygame  # lazy import
            pygame.init()
            pygame.mouse.set_visible(False)
            self._pg = pygame
            self._screen = pygame.display.set_mode((self.width, self.height), pygame.FULLSCREEN)
            w, h = self._screen.get_size()
            if (w, h) != (self.width, self.height):
                log.warning("screen is %dx%d, config expects %dx%d", w, h, self.width, self.height)
                self.width, self.height = w, h
        elif self.driver == "fbdev":
            self._fb_path = cfg.get("fb_device", "/dev/fb0")
            self._fb = open(self._fb_path, "r+b")
        else:
            raise ValueError(f"unknown display driver {self.driver!r}")

    def show(self, frame: np.ndarray) -> None:
        g = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        if self._pg is not None:
            rgb = np.repeat(g[:, :, None], 3, axis=2)
            surf = self._pg.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
            self._screen.blit(surf, (0, 0))
            self._pg.display.flip()  # typically waits for vsync
            self._pg.event.pump()
        else:
            # assume 32 bpp XRGB framebuffer at display size
            xrgb = np.repeat(g[:, :, None], 4, axis=2)
            xrgb[:, :, 3] = 0
            self._fb.seek(0)
            self._fb.write(xrgb.tobytes())
            self._fb.flush()

    def close(self) -> None:
        if self._pg is not None:
            self._pg.quit()
        if self._fb is not None:
            self._fb.close()
