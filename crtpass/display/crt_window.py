"""CRT output window used by the touchscreen UI (labwc / windowed / dummy).

The capture pipeline still talks to a Display that accepts float32 grayscale
frames. Under labwc this backend owns a dedicated SDL2 window titled
``CRT-Pass Composite-1`` so the compositor can fullscreen it on the AV output
without touching the DSI touch UI window.
"""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

from . import Display
from .labwc import CRT_TITLE

log = logging.getLogger(__name__)


def _opaque_rgb_surface(pygame, surf):
    """Return an opaque 24-bit RGB surface for SDL2 Texture.from_surface.

    Surfaces with SRCALPHA or a zero alpha channel can upload as fully
    transparent textures on Wayland, which made the DSI preview look blank
    after the switch to pygame._sdl2 Renderers.
    """
    if surf.get_bitsize() != 24 or (surf.get_flags() & pygame.SRCALPHA):
        surf = surf.convert(24)
    try:
        surf.set_alpha(None)
    except Exception:
        pass
    return surf


def _request_fullscreen(window) -> None:
    """Ask SDL for Wayland fullscreen after the window exists.

    ``fullscreen_desktop`` at creation is unreliable on labwc. A later
    ``set_fullscreen(True)`` maps to xdg fullscreen, which covers wf-panel-pi.
    """
    try:
        window.show()
    except Exception:
        pass
    try:
        window.set_fullscreen(True)
    except Exception as e:
        log.debug("set_fullscreen failed: %s", e)


def _frame_surface(pygame, frame: np.ndarray):
    g = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
    rgb = np.repeat(g[:, :, None], 3, axis=2)
    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    return _opaque_rgb_surface(pygame, surf)


class CrtWindowDisplay(Display):
    """SDL2 CRT window. Does not call ``pygame.display.set_mode``."""

    def __init__(self, width: int, height: int, position: tuple[int, int] = (0, 0),
                 fullscreen: bool = False, caption: str = CRT_TITLE):
        import pygame
        from pygame._sdl2.video import Renderer, Window

        if not pygame.get_init():
            pygame.init()
        if not pygame.display.get_init():
            pygame.display.init()
        self._pg = pygame
        self.width = int(width)
        self.height = int(height)
        self.caption = caption
        # Wayland ignores absolute positions; labwc window rules place the
        # titled surface. Position is still passed as a hint for X11/dummy.
        self._window = Window(caption, size=(self.width, self.height),
                              position=position, borderless=True,
                              fullscreen_desktop=bool(fullscreen))
        if fullscreen:
            _request_fullscreen(self._window)
        self._renderer = Renderer(self._window)
        self.history_frame = np.zeros((self.height, self.width), np.float32)
        try:
            pygame.mouse.set_visible(False)
        except Exception:
            pass

    def show(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width):
            raise ValueError(f"display frame shape {frame.shape} != {(self.height, self.width)}")
        self.history_frame = frame.astype(np.float32)
        from pygame._sdl2.video import Texture
        surf = _frame_surface(self._pg, frame)
        tex = Texture.from_surface(self._renderer, surf)
        self._renderer.clear()
        self._renderer.blit(tex)
        self._renderer.present()

    def close(self) -> None:
        try:
            self._window.destroy()
        except Exception:
            pass


class CrtFramePump:
    """Marshal Composite-1 presents onto the SDL / Wayland owner thread.

    Background workers call ``submit``. The main UI loop calls ``pump``, which
    performs the actual texture upload and ``present``, then wakes the waiter.
    """

    def __init__(self, present, timeout_s: float = 8.0):
        self._present = present
        self.timeout_s = float(timeout_s)
        self._owner = threading.get_ident()
        self._lock = threading.Lock()
        self._pending: np.ndarray | None = None
        self._seq = 0
        self._done = 0
        self._ack = threading.Event()
        self._ack.set()
        self.present_threads: list[int] = []

    def submit(self, frame: np.ndarray) -> None:
        if threading.get_ident() == self._owner:
            self._present_now(frame)
            return
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._pending = np.asarray(frame, dtype=np.float32).copy()
            self._ack.clear()
        deadline_ok = False
        # Wait until pump() has presented this sequence (or a later one).
        waited = 0.0
        step = 0.01
        while waited <= self.timeout_s:
            if self._done >= seq:
                deadline_ok = True
                break
            self._ack.wait(step)
            waited += step
        if not deadline_ok and self._done < seq:
            raise TimeoutError("Composite-1 present timed out waiting for the UI thread")

    def pump(self) -> bool:
        """Present one pending CRT frame. Must run on the owner thread."""
        with self._lock:
            frame = self._pending
            seq = self._seq
            self._pending = None
        if frame is None:
            return False
        self._present_now(frame)
        with self._lock:
            self._done = max(self._done, seq)
            self._ack.set()
        return True

    def wake(self) -> None:
        """Unblock a waiter without presenting, used during shutdown."""
        with self._lock:
            self._done = self._seq
            self._pending = None
            self._ack.set()

    def _present_now(self, frame: np.ndarray) -> None:
        self.present_threads.append(threading.get_ident())
        self._present(frame)


class DualWindowHost:
    """Two SDL2 windows: CRT patterns on Composite-1, touch UI on DSI-1."""

    def __init__(self, crt_size: tuple[int, int], ui_size: tuple[int, int],
                 crt_pos: tuple[int, int] = (0, 0), ui_pos: tuple[int, int] = (720, 0),
                 crt_title: str = CRT_TITLE, ui_title: str = "CRT-Pass DSI-1"):
        import pygame
        from pygame._sdl2.video import Renderer, Window

        if not pygame.get_init():
            pygame.init()
        if not pygame.display.get_init():
            pygame.display.init()
        self._pg = pygame
        self.crt_size = (int(crt_size[0]), int(crt_size[1]))
        self.ui_size = (int(ui_size[0]), int(ui_size[1]))
        # Dummy/CI drivers stay windowed. On Wayland, request fullscreen after
        # show so the surface covers wf-panel-pi. labwc SetFullscreen is the
        # compositor-side guarantee; ToggleFullscreen would undo an already
        # fullscreen window.
        fs = os.environ.get("SDL_VIDEODRIVER") != "dummy"
        self.crt = Window(crt_title, size=self.crt_size, position=crt_pos,
                          borderless=True, fullscreen_desktop=False)
        self.ui = Window(ui_title, size=self.ui_size, position=ui_pos,
                         borderless=True, fullscreen_desktop=False)
        if fs:
            _request_fullscreen(self.crt)
            _request_fullscreen(self.ui)
        self.crt_renderer = Renderer(self.crt)
        self.ui_renderer = Renderer(self.ui)
        self._crt_pump = CrtFramePump(self._present_crt_now)

    def present_crt(self, frame: np.ndarray) -> None:
        """Queue or present a CRT frame. Safe to call from a worker thread."""
        self._crt_pump.submit(frame)

    def pump_crt(self) -> bool:
        """Present any frame a worker submitted. Call from the UI thread."""
        return self._crt_pump.pump()

    def _present_crt_now(self, frame: np.ndarray) -> None:
        from pygame._sdl2.video import Texture
        surf = _frame_surface(self._pg, frame)
        if surf.get_size() != self.crt_size:
            surf = self._pg.transform.scale(surf, self.crt_size)
        tex = Texture.from_surface(self.crt_renderer, surf)
        self.crt_renderer.clear()
        self.crt_renderer.blit(tex)
        self.crt_renderer.present()

    def present_ui(self, surf) -> None:
        from pygame._sdl2.video import Texture
        opaque = _opaque_rgb_surface(self._pg, surf)
        tex = Texture.from_surface(self.ui_renderer, opaque)
        self.ui_renderer.clear()
        self.ui_renderer.blit(tex)
        self.ui_renderer.present()

    def close(self) -> None:
        try:
            self._crt_pump.wake()
        except Exception:
            pass
        for win in (self.crt, self.ui):
            try:
                win.destroy()
            except Exception:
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
