"""Batch-run monitor state: counters, progress, elapsed time and ETA.

The UI updates this once per captured pass so the Pi 3B+ is not asked to
refresh scopes at preview rates during a long job.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def format_hms(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:  # NaN
        return "--:--"
    s = int(round(float(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


@dataclass
class RunMonitor:
    total_frames: int = 0
    passes_per_frame: int = 3
    frame_index: int = 0
    pass_index: int = 0
    pass_name: str = ""
    captures_done: int = 0
    started_at: float | None = None
    paused_accum: float = 0.0
    pause_started: float | None = None
    paused: bool = False
    stopped: bool = False
    finished: bool = False
    status: str = "idle"
    last_source: object = None
    last_capture: object = None
    extra: dict = field(default_factory=dict)

    @property
    def total_passes(self) -> int:
        return max(0, int(self.total_frames) * int(self.passes_per_frame))

    def start(self, now: float, total_frames: int, passes_per_frame: int) -> None:
        self.total_frames = int(total_frames)
        self.passes_per_frame = int(passes_per_frame)
        self.frame_index = 0
        self.pass_index = 0
        self.pass_name = ""
        self.captures_done = 0
        self.started_at = float(now)
        self.paused_accum = 0.0
        self.pause_started = None
        self.paused = False
        self.stopped = False
        self.finished = False
        self.status = "running"
        self.last_source = None
        self.last_capture = None

    def pause(self, now: float) -> None:
        if self.started_at is None or self.paused or self.finished:
            return
        self.paused = True
        self.pause_started = float(now)
        self.status = "paused"

    def resume(self, now: float) -> None:
        if not self.paused:
            return
        if self.pause_started is not None:
            self.paused_accum += max(0.0, float(now) - self.pause_started)
        self.pause_started = None
        self.paused = False
        self.status = "running"

    def stop(self, now: float) -> None:
        if self.paused:
            self.resume(now)
        self.stopped = True
        self.status = "stopped"

    def note_pass(self, now: float, frame_index: int, pass_index: int, pass_name: str,
                  source=None, capture=None) -> None:
        self.frame_index = int(frame_index)
        self.pass_index = int(pass_index)
        self.pass_name = str(pass_name)
        self.captures_done += 1
        if source is not None:
            self.last_source = source
        if capture is not None:
            self.last_capture = capture
        if self.captures_done >= self.total_passes > 0:
            self.finished = True
            self.status = "done"

    def elapsed(self, now: float) -> float:
        if self.started_at is None:
            return 0.0
        end = float(now)
        extra_pause = 0.0
        if self.paused and self.pause_started is not None:
            extra_pause = max(0.0, end - self.pause_started)
        return max(0.0, end - self.started_at - self.paused_accum - extra_pause)

    def progress(self) -> float:
        total = self.total_passes
        if total <= 0:
            return 0.0
        return min(1.0, self.captures_done / total)

    def eta(self, now: float) -> float | None:
        if self.captures_done <= 0 or self.finished:
            return 0.0 if self.finished else None
        elapsed = self.elapsed(now)
        if elapsed <= 0:
            return None
        remaining = self.total_passes - self.captures_done
        return elapsed / self.captures_done * remaining

    def snapshot(self, now: float) -> dict:
        return {
            "status": self.status,
            "frame_index": self.frame_index,
            "pass_index": self.pass_index,
            "pass_name": self.pass_name,
            "captures_done": self.captures_done,
            "total_passes": self.total_passes,
            "total_frames": self.total_frames,
            "progress": self.progress(),
            "elapsed": self.elapsed(now),
            "elapsed_hms": format_hms(self.elapsed(now)),
            "eta": self.eta(now),
            "eta_hms": format_hms(self.eta(now)),
            "paused": self.paused,
            "stopped": self.stopped,
            "finished": self.finished,
        }
