"""EXR sequence exporter (optional backend, for later compositing / VFX work).

Writes one 32-bit float OpenEXR per source frame through ffmpeg's EXR encoder
(no OpenCV/OpenEXR Python dependency needed):
  <dir>/composite/composite_%06d.exr   RGB (gbrpf32le)
  <dir>/<pass>/<pass>_%06d.exr         grayscale pass (grayf32le)

Future: multi-channel/multi-part EXR holding all passes in one file per frame,
and the CRT alpha/matte pass as the EXR alpha channel.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


class ExrSequenceWriter:
    def __init__(self, out_dir: str | Path, width: int, height: int, pass_names: list[str],
                 composite: bool = True):
        self.dir = Path(out_dir)
        self.w, self.h = width, height
        self.pass_names = list(pass_names)
        self.composite = composite
        self.n = 0
        for n in (["composite"] if composite else []) + self.pass_names:
            (self.dir / n).mkdir(parents=True, exist_ok=True)

    def _write(self, path: Path, img: np.ndarray, fmt: str) -> None:
        data = np.clip(img, 0, 1).astype("<f4").tobytes()
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt,
               "-s", f"{self.w}x{self.h}", "-i", "-", "-frames:v", "1",
               "-c:v", "exr", "-compression", "3", str(path)]  # 3 = ZIP16
        subprocess.run(cmd, input=data, check=True, capture_output=True)

    def write_frame(self, passes: dict[str, np.ndarray], composite: np.ndarray | None) -> None:
        i = self.n + 1
        if self.composite and composite is not None:
            self._write(self.dir / "composite" / f"composite_{i:06d}.exr", composite, "gbrpf32le")
        for n in self.pass_names:
            self._write(self.dir / n / f"{n}_{i:06d}.exr", passes[n], "grayf32le")
        self.n += 1

    def close(self) -> Path:
        return self.dir

    def abort(self) -> None:
        pass
