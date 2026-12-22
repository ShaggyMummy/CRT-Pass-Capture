"""Procedural SMPTE-style colour-bar demo for the RUN tab.

Used when no ``--input`` clip is given so Joshua can watch live motion on the
CRT and capture a complete demo pass with no external files.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Classic 75% bars, RGB 0-1
_BARS = np.array([
    [0.75, 0.75, 0.75],  # gray
    [0.75, 0.75, 0.00],  # yellow
    [0.00, 0.75, 0.75],  # cyan
    [0.00, 0.75, 0.00],  # green
    [0.75, 0.00, 0.75],  # magenta
    [0.75, 0.00, 0.00],  # red
    [0.00, 0.00, 0.75],  # blue
], dtype=np.float32)


def render_colorbars(width: int = 640, height: int = 480, t: float = 0.0,
                     fps: float = 24.0) -> np.ndarray:
    """Return an RGB uint8 4:3 SMPTE-style frame with a moving sweep + timecode."""
    w, h = int(width), int(height)
    img = np.zeros((h, w, 3), dtype=np.float32)
    bar_h = int(h * 0.67)
    n = len(_BARS)
    for i, color in enumerate(_BARS):
        x0 = int(round(i * w / n))
        x1 = int(round((i + 1) * w / n))
        img[:bar_h, x0:x1] = color
    # reverse castellations
    mid_h = int(h * 0.75)
    for i, color in enumerate(_BARS[::-1]):
        x0 = int(round(i * w / n))
        x1 = int(round((i + 1) * w / n))
        img[bar_h:mid_h, x0:x1] = color * 0.75
    img[mid_h:, :] = 0.08
    # pluge-ish blocks
    img[mid_h:, : w // 6] = 0.0
    img[mid_h:, w // 6: w // 3] = 0.15
    img[mid_h:, -w // 6:] = 1.0
    # animated vertical sweep so the CRT shows live motion
    sweep = int((t * 80.0) % w)
    img[:, max(0, sweep - 2):min(w, sweep + 2)] = 1.0
    rgb = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    frame_i = int(round(t * fps))
    label = f"CRT-PASS DEMO  {frame_i:04d}  {fps:.2f}fps"
    cv2.putText(rgb, label, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (240, 240, 240), 1, cv2.LINE_AA)
    return rgb


def write_demo_clip(path: str | Path, *, seconds: float = 2.0, fps: float = 24.0,
                    width: int = 640, height: int = 480) -> Path:
    """Write a short looping colour-bar MKV the pipeline can ingest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(round(seconds * fps)))
    # Prefer ffmpeg when present so the file matches other pipeline clips.
    import shutil
    import subprocess
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        raw = path.with_suffix(".rgb")
        with raw.open("wb") as fh:
            for i in range(n):
                fh.write(render_colorbars(width, height, t=i / fps, fps=fps).tobytes())
        cmd = [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", str(raw),
               "-an", "-c:v", "ffv1", str(path)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raw.unlink(missing_ok=True)
        return path
    # Fallback: OpenCV mp4
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(n):
        frame = render_colorbars(width, height, t=i / fps, fps=fps)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return path
