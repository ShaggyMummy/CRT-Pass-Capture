"""Outbox clip browser and a tiny OpenCV player for the CLIPS tab."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLIP_EXTS = {".mkv", ".mp4", ".mov", ".avi", ".mxf"}


@dataclass
class ClipInfo:
    path: Path
    name: str
    size_bytes: int
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frames: int = 0
    duration_s: float = 0.0

    @property
    def label(self) -> str:
        mb = self.size_bytes / (1024 * 1024)
        dur = f"{self.duration_s:.1f}s" if self.duration_s else "—"
        res = f"{self.width}x{self.height}" if self.width else "—"
        return f"{self.name}  {res}  {dur}  {mb:.1f}MB"


def probe_clip(path: Path) -> ClipInfo:
    info = ClipInfo(path=path, name=path.name, size_bytes=path.stat().st_size)
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.isOpened():
            info.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            info.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            info.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            info.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if info.fps > 1e-3 and info.frames > 0:
                info.duration_s = info.frames / info.fps
    finally:
        cap.release()
    return info


def list_clips(directory: str | Path) -> list[ClipInfo]:
    root = Path(directory)
    if not root.exists():
        return []
    files = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in CLIP_EXTS]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [probe_clip(p) for p in files]


class ClipPlayer:
    def __init__(self):
        self.clips: list[ClipInfo] = []
        self.index = 0
        self.playing = False
        self.loop = True
        self._cap = None
        self.frame = np.zeros((240, 320), np.float32)
        self.frame_index = 0

    def refresh(self, directory: str | Path) -> list[ClipInfo]:
        current = self.current.path if self.current else None
        self.clips = list_clips(directory)
        if current:
            for i, c in enumerate(self.clips):
                if c.path == current:
                    self.index = i
                    break
            else:
                self.index = 0
                self._close()
        else:
            self.index = 0
        return self.clips

    @property
    def current(self) -> ClipInfo | None:
        if not self.clips:
            return None
        self.index = int(max(0, min(self.index, len(self.clips) - 1)))
        return self.clips[self.index]

    def select(self, index: int) -> None:
        if not self.clips:
            return
        self.index = int(max(0, min(index, len(self.clips) - 1)))
        self._open()

    def next(self) -> None:
        if self.clips:
            self.select((self.index + 1) % len(self.clips))

    def prev(self) -> None:
        if self.clips:
            self.select((self.index - 1) % len(self.clips))

    def toggle_play(self) -> None:
        if not self.clips:
            self.playing = False
            return
        self.playing = not self.playing
        if self.playing:
            self._open()

    def toggle_loop(self) -> None:
        self.loop = not self.loop

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _open(self) -> None:
        self._close()
        clip = self.current
        if clip is None:
            return
        self._cap = cv2.VideoCapture(str(clip.path))
        self.frame_index = 0

    def tick(self) -> np.ndarray:
        if not self.playing:
            return self.frame
        if self._cap is None:
            self._open()
        if self._cap is None:
            return self.frame
        ok, frame = self._cap.read()
        if not ok or frame is None:
            if self.loop:
                self._open()
                if self._cap is not None:
                    ok, frame = self._cap.read()
            else:
                self.playing = False
                return self.frame
        if ok and frame is not None:
            if frame.ndim == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            self.frame = gray.astype(np.float32) / 255.0
            self.frame_index += 1
        return self.frame

    def close(self) -> None:
        self.playing = False
        self._close()
