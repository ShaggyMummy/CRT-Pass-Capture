"""Live camera controls persisted to ``work/camera.json``."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ..mono import MONO_METHODS, normalize_method

RESOLUTIONS = ((640, 480), (1280, 960), (1640, 1232), (1920, 1080))
FRAMERATES = (24.0, 29.97, 30.0, 59.94, 60.0)
# NTSC-friendly shutters plus a few shorter stops, in seconds.
SHUTTERS = (1 / 120, 1 / 100, 1 / 60, 1 / 50, 1 / 30, 1 / 24, 1 / 15)


@dataclass
class CameraSettings:
    exposure_s: float = 1 / 60
    analogue_gain: float = 1.0
    ae_auto: bool = False
    width: int = 1640
    height: int = 1232
    fps: float = 30.0
    contrast: float = 1.0
    sharpness: float = 1.0
    ev: float = 0.0
    awb_auto: bool = False
    mono: str = "LUMA"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["mono"] = normalize_method(self.mono)
        d["iso"] = self.iso
        return d

    @property
    def iso(self) -> int:
        return int(round(max(0.1, float(self.analogue_gain)) * 100))

    @property
    def shutter_label(self) -> str:
        us = int(round(self.exposure_s * 1e6))
        if self.exposure_s > 0:
            n = 1.0 / self.exposure_s
            if abs(n - round(n)) < 0.05:
                return f"1/{int(round(n))}  {us}µs"
        return f"{us}µs"

    @classmethod
    def from_dict(cls, data: dict | None) -> "CameraSettings":
        data = data or {}
        s = cls()
        if "exposure_s" in data:
            s.exposure_s = float(data["exposure_s"])
        elif "exposure_us" in data:
            s.exposure_s = float(data["exposure_us"]) / 1e6
        s.analogue_gain = float(data.get("analogue_gain", s.analogue_gain))
        s.ae_auto = bool(data.get("ae_auto", s.ae_auto))
        s.width = int(data.get("width", s.width))
        s.height = int(data.get("height", s.height))
        s.fps = float(data.get("fps", s.fps))
        s.contrast = float(data.get("contrast", s.contrast))
        s.sharpness = float(data.get("sharpness", s.sharpness))
        s.ev = float(data.get("ev", s.ev))
        s.awb_auto = bool(data.get("awb_auto", s.awb_auto))
        s.mono = normalize_method(data.get("mono", s.mono))
        return s.clamp()

    def clamp(self) -> "CameraSettings":
        self.exposure_s = float(min(0.2, max(1 / 1000, self.exposure_s)))
        self.analogue_gain = float(min(16.0, max(1.0, self.analogue_gain)))
        self.contrast = float(min(2.0, max(0.0, self.contrast)))
        self.sharpness = float(min(4.0, max(0.0, self.sharpness)))
        self.ev = float(min(8.0, max(-8.0, self.ev)))
        self.mono = normalize_method(self.mono)
        self.width = int(max(160, self.width))
        self.height = int(max(120, self.height))
        self.fps = float(max(1.0, self.fps))
        return self

    def cycle_shutter(self, delta: int) -> "CameraSettings":
        idx = min(range(len(SHUTTERS)), key=lambda i: abs(SHUTTERS[i] - self.exposure_s))
        idx = int(max(0, min(len(SHUTTERS) - 1, idx + int(delta))))
        self.exposure_s = SHUTTERS[idx]
        self.ae_auto = False
        return self

    def nudge_gain(self, delta: float) -> "CameraSettings":
        self.analogue_gain = float(self.analogue_gain) + float(delta)
        self.ae_auto = False
        return self.clamp()

    def cycle_resolution(self, delta: int = 1) -> "CameraSettings":
        cur = (self.width, self.height)
        idx = RESOLUTIONS.index(cur) if cur in RESOLUTIONS else 2
        self.width, self.height = RESOLUTIONS[(idx + int(delta)) % len(RESOLUTIONS)]
        return self

    def cycle_fps(self, delta: int = 1) -> "CameraSettings":
        idx = FRAMERATES.index(self.fps) if self.fps in FRAMERATES else 2
        self.fps = FRAMERATES[(idx + int(delta)) % len(FRAMERATES)]
        return self

    def cycle_mono(self, delta: int = 1) -> "CameraSettings":
        idx = MONO_METHODS.index(self.mono) if self.mono in MONO_METHODS else 0
        self.mono = MONO_METHODS[(idx + int(delta)) % len(MONO_METHODS)]
        return self


def load_camera_settings(cfg: dict, sidecar: str | Path | None = None) -> CameraSettings:
    cam = cfg.get("camera") or {}
    base = CameraSettings.from_dict({
        "exposure_us": cam.get("exposure_us", 16683),
        "analogue_gain": cam.get("analogue_gain", 1.0),
        "width": cam.get("width", 1640),
        "height": cam.get("height", 1232),
        "fps": cam.get("fps", 30),
        "mono": (cfg.get("ui") or {}).get("mono", "LUMA"),
    })
    path = Path(sidecar) if sidecar else None
    if path is None:
        work = (cfg.get("paths") or {}).get("work")
        if work:
            path = Path(work) / "camera.json"
    if path is not None and path.exists():
        try:
            base = CameraSettings.from_dict(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return base


def save_camera_settings(settings: CameraSettings, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings.as_dict(), indent=2) + "\n")
    return path
