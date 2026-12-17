"""Source decoding through ffmpeg: probe a file and stream RGB frames."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator

import numpy as np


@dataclass
class SourceInfo:
    path: str
    width: int
    height: int
    fps: Fraction
    n_frames: int
    duration: float
    has_audio: bool
    audio_codec: str | None = None


def probe(path: str) -> SourceInfo:
    cmd = ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", path]
    data = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        raise ValueError(f"{path}: no video stream")
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    fps = Fraction(v.get("avg_frame_rate") or "0/1")
    if fps == 0:
        fps = Fraction(v.get("r_frame_rate", "30/1"))
    n = int(v.get("nb_read_frames") or v.get("nb_frames") or 0)
    dur = float(v.get("duration") or data.get("format", {}).get("duration") or 0)
    return SourceInfo(path, int(v["width"]), int(v["height"]), fps, n, dur, a is not None,
                      a["codec_name"] if a else None)


def iter_frames(path: str, width: int, height: int) -> Iterator[np.ndarray]:
    """Yield float32 RGB frames in [0, 1]."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    nbytes = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            arr = np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            yield arr.astype(np.float32) / 255.0
    finally:
        proc.stdout.close()
        proc.wait()
