"""Pluggable pass timing strategies.

The capture timing (how long to hold each pass, when a camera frame is safe to
keep) will be tuned empirically on the real CRT, so the policy lives behind a
small interface. v0 ships ``hold_settle``:

  1. show the pass
  2. (optional) wait for a hardware vsync/trigger hook
  3. wait ``settle_refreshes`` CRT refreshes so the phosphor and the display
     pipeline have caught up
  4. throw away ``discard_after_change`` camera frames (may show the old pass)
  5. keep the next camera frame whose exposure started after the settle time
  6. verify the marker; on mismatch re-show and retry
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)


class Trigger(ABC):
    """Hook for a future hardware sync (CRT vsync or camera trigger on a GPIO)."""

    @abstractmethod
    def wait(self, timeout_s: float) -> bool:
        """Block until the next sync event. Return True if one was seen."""


class NoTrigger(Trigger):
    """Default: no hardware trigger; timing relies on settle delays only."""

    def wait(self, timeout_s: float) -> bool:
        return True


class GpioTrigger(Trigger):
    """TODO(hardware): wait on a GPIO edge from the CRT vsync / camera trigger.

    Not implemented in v0. Wiring and pin choice are open hardware questions.
    """

    def __init__(self, pin: int):
        self.pin = pin

    def wait(self, timeout_s: float) -> bool:
        raise NotImplementedError("GPIO vsync trigger is not implemented yet")


@dataclass
class Capture:
    image: np.ndarray
    timestamp_ns: int | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class StrategyStats:
    captures: int = 0
    discarded: int = 0
    verify_failures: int = 0
    retries: int = 0
    failed_steps: int = 0


class StrategyError(RuntimeError):
    pass


class CaptureStrategy(ABC):
    name = "base"

    @abstractmethod
    def acquire(self, display_frame: np.ndarray, check: Callable[[np.ndarray], tuple[bool, str]],
                label: str) -> np.ndarray:
        """Show ``display_frame`` and return a verified camera capture."""


class HoldSettleStrategy(CaptureStrategy):
    name = "hold_settle"

    def __init__(self, display, camera, clock, trigger: Trigger | None = None, *,
                 refresh_hz: float = 59.94, hold_refreshes: int = 3, settle_refreshes: int = 2,
                 discard_after_change: int = 1, max_retries: int = 4,
                 use_trigger: bool = False, stats: StrategyStats | None = None):
        self.display = display
        self.camera = camera
        self.clock = clock
        self.trigger = trigger or NoTrigger()
        self.refresh_s = 1.0 / refresh_hz
        self.hold_refreshes = hold_refreshes
        self.settle_refreshes = settle_refreshes
        self.discard_after_change = discard_after_change
        self.max_retries = max_retries
        self.use_trigger = use_trigger
        self.stats = stats or StrategyStats()

    def _present(self, frame: np.ndarray) -> float:
        """Show a frame; return the clock time at which it is settled."""
        self.display.show(frame)
        if self.use_trigger:
            self.trigger.wait(timeout_s=2 * self.refresh_s)
        t = self.clock.now()
        settle = max(self.settle_refreshes, 0) * self.refresh_s
        self.clock.sleep(settle)
        return t + settle

    def _grab_fresh(self, not_before: float) -> Capture | None:
        """Discard N frames, then return the first frame exposed after ``not_before``."""
        for _ in range(self.discard_after_change):
            self.camera.capture()
            self.stats.discarded += 1
        # bounded loop: skip frames whose exposure started before the settle deadline
        for _ in range(8):
            cap = self.camera.capture()
            self.stats.captures += 1
            if cap is None:
                continue  # dropped camera frame
            start = cap.meta.get("exposure_start_s")
            if start is not None and start < not_before:
                self.stats.discarded += 1
                continue
            return cap
        return None

    def acquire(self, display_frame, check, label):
        for attempt in range(self.max_retries + 1):
            ready = self._present(display_frame)
            cap = self._grab_fresh(ready)
            ok, reason = (False, "no fresh camera frame") if cap is None else check(cap.image)
            if ok:
                # keep the pass up for the configured hold time (phosphor stability)
                extra = (self.hold_refreshes - self.settle_refreshes) * self.refresh_s
                if extra > 0:
                    self.clock.sleep(extra)
                return cap.image
            self.stats.verify_failures += 1
            if attempt < self.max_retries:
                self.stats.retries += 1
            log.warning("%s: capture rejected (%s), attempt %d/%d", label, reason,
                        attempt + 1, self.max_retries + 1)
        self.stats.failed_steps += 1
        raise StrategyError(f"{label}: no verified capture after {self.max_retries + 1} attempts")


class FrameSteppedStrategy(HoldSettleStrategy):
    """Default strategy for the HQ Camera (IMX477, rolling shutter) on the Pi 3B+.

    Each pass is held completely static on the CRT and photographed with a long
    exposure lasting a whole number of NTSC field periods (1/59.94 s each).
    Default 4 fields = 4/59.94 s = 66.7 ms (~1/15 s). Because the exposure spans
    whole fields, every scanline integrates the same number of CRT refreshes, so
    the rolling shutter leaves no scanline banding, and the long exposure
    averages the interlaced fields.

    Sequence per pass (and per retry):
      1. show the pass and leave it static
      2. wait ``settle_fields`` field periods (phosphor + display pipeline)
      3. discard ``discard_after_change`` captures (default 1: the first capture
         after the change, which may still show the previous pass)
      4. take a long exposure that starts after the settle time
      5. check the marker; on mismatch, re-run from 1
    """
    name = "frame_stepped"

    def __init__(self, display, camera, clock, trigger=None, *, field_hz: float = 59.94,
                 exposure_fields: int = 4, settle_fields: int = 2, discard_after_change: int = 1,
                 max_retries: int = 4, use_trigger: bool = False,
                 stats: StrategyStats | None = None):
        if exposure_fields < 1:
            raise ValueError("exposure_fields must be >= 1")
        self.field_s = 1.0 / field_hz
        self.exposure_fields = int(exposure_fields)
        self.exposure_s = self.exposure_fields * self.field_s
        # ask the camera for this exposure (both backends honour exposure_override_s)
        camera.exposure_override_s = self.exposure_s
        super().__init__(display, camera, clock, trigger, refresh_hz=field_hz,
                         hold_refreshes=settle_fields, settle_refreshes=settle_fields,
                         discard_after_change=discard_after_change, max_retries=max_retries,
                         use_trigger=use_trigger, stats=stats)


class LiveGlobalShutterStrategy(CaptureStrategy):
    """FUTURE: live / hardware-synced capture at 60 fps with a global-shutter
    camera (e.g. GS Camera IMX296). Not implemented in v0; kept as a named
    strategy so it can be added without changing the pipeline."""
    name = "live_gs_60fps"

    def __init__(self, *a, **k):
        raise NotImplementedError("live_gs_60fps is a future strategy (global shutter, live 60 fps)")

    def acquire(self, display_frame, check, label):  # pragma: no cover
        raise NotImplementedError


STRATEGIES = {
    "frame_stepped": FrameSteppedStrategy,
    "hold_settle": HoldSettleStrategy,
    "live_gs_60fps": LiveGlobalShutterStrategy,
}


def make_strategy(name: str, *args, **kwargs) -> CaptureStrategy:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(STRATEGIES)}")
    return STRATEGIES[name](*args, **kwargs)
