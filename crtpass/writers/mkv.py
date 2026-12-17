"""Multi-track MKV writer.

Track layout:
  v:0        combined colour composite (R, G, B passes stacked), FFV1 gbrp16le, title "Composite"
  v:1..v:N   one lossless grayscale track per pass, FFV1 gray16le (or gray), titles "R", "G", "B"...
  a:0        source audio, stream-copied, if the source has audio

Every video track gets the same frame rate and frame count as the source, so
timestamps are identical across tracks. Frames are spooled to raw temporary
files during capture and muxed with one ffmpeg call at the end.
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..stitch import to_uint16

log = logging.getLogger(__name__)


class MkvWriter:
    def __init__(self, out_path: str | Path, width: int, height: int, fps: Fraction,
                 pass_names: list[str], source_path: str | None = None, copy_audio: bool = True,
                 pass_pix_fmt: str = "gray16le", work_dir: str | Path | None = None,
                 composite: bool = True):
        if pass_pix_fmt not in ("gray16le", "gray"):
            raise ValueError("pass_pix_fmt must be gray16le or gray")
        self.out_path = Path(out_path)
        self.w, self.h = width, height
        self.fps = Fraction(fps)
        self.pass_names = list(pass_names)
        self.source_path = source_path
        self.copy_audio = copy_audio
        self.pass_pix_fmt = pass_pix_fmt
        self.composite = composite
        self._tmp = tempfile.TemporaryDirectory(prefix="crtpass_", dir=work_dir)
        tmp = Path(self._tmp.name)
        self._files = {}
        names = (["Composite"] if composite else []) + self.pass_names
        for n in names:
            self._files[n] = open(tmp / f"{n}.raw", "wb")
        self.frames_written = 0

    def _enc(self, img: np.ndarray, fmt: str) -> bytes:
        if fmt == "gray":
            return np.round(np.clip(img, 0, 1) * 255).astype(np.uint8).tobytes()
        return to_uint16(img).tobytes()

    def write_frame(self, passes: dict[str, np.ndarray], composite: np.ndarray | None) -> None:
        if self.composite:
            if composite is None:
                raise ValueError("composite track requested but no composite image given")
            # packed RGB 16-bit; ffmpeg converts to planar gbrp16le for FFV1
            self._files["Composite"].write(to_uint16(composite).tobytes())
        for n in self.pass_names:
            self._files[n].write(self._enc(passes[n], self.pass_pix_fmt))
        self.frames_written += 1

    def _raw_input(self, fmt: str, path) -> list[str]:
        return ["-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{self.w}x{self.h}",
                "-r", f"{self.fps.numerator}/{self.fps.denominator}", "-i", str(path)]

    def close(self, audio_from: str | None = None) -> Path:
        for f in self._files.values():
            f.close()
        tmp = Path(self._tmp.name)
        cmd = ["ffmpeg", "-v", "error", "-y"]
        idx = 0
        vmaps = []
        if self.composite:
            cmd += self._raw_input("rgb48le", tmp / "Composite.raw")
            vmaps.append((idx, "Composite"))
            idx += 1
        for n in self.pass_names:
            cmd += self._raw_input(self.pass_pix_fmt, tmp / f"{n}.raw")
            vmaps.append((idx, n))
            idx += 1
        audio_src = audio_from or self.source_path
        if self.copy_audio and audio_src:
            cmd += ["-i", str(audio_src)]
            audio_idx = idx
        else:
            audio_idx = None
        for i, _ in vmaps:
            cmd += ["-map", f"{i}:v:0"]
        if audio_idx is not None:
            cmd += ["-map", f"{audio_idx}:a:0?"]
        cmd += ["-c:v", "ffv1", "-level", "3"]
        if audio_idx is not None:
            cmd += ["-c:a", "copy"]
        for out_i, (_, title) in enumerate(vmaps):
            cmd += [f"-metadata:s:v:{out_i}", f"title={title}"]
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        part = self.out_path.with_suffix(".part.mkv")
        cmd += ["-f", "matroska", str(part)]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"ffmpeg mux failed: {e.stderr}") from e
        part.replace(self.out_path)
        self._tmp.cleanup()
        return self.out_path

    def abort(self) -> None:
        for f in self._files.values():
            if not f.closed:
                f.close()
        self._tmp.cleanup()
