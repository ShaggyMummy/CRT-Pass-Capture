"""Configuration loaded from a YAML file, with defaults. Relative paths are
resolved against the config file's directory, so no paths are hard-coded."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "paths": {
        "inbox": "inbox",
        "outbox": "outbox",
        "work": "work",          # temp spool + calibration
        "done": "inbox/done",    # processed sources are moved here
        "failed": "inbox/failed",
        "calibration": "work/calibration.npz",
    },
    "backend": {"display": "simulator", "camera": "simulator"},
    "display": {"width": 720, "height": 480, "refresh_hz": 59.94,
                "driver": "pygame", "sdl_driver": "kmsdrm", "fb_device": "/dev/fb0"},
    "camera": {"width": 960, "height": 720, "fps": 60, "exposure_us": 8000,
               "analogue_gain": 1.0, "colour_gains": [1.0, 1.0], "lens_position": 0.0,
               # Pi 3B+ / HQ Camera (IMX477) options
               "sensor_mode": None,      # e.g. {"output_size": [2028, 1520], "bit_depth": 12}
               "buffer_count": 2,        # keep small: Pi 3B+ has 1 GB RAM
               "save_raw_dng": False,    # optional: also save each kept capture as DNG
               "raw_dir": "work/raw"},
    "passes": {"sequence": ["R", "G", "B"]},
    "timing": {"strategy": "frame_stepped",  # frame_stepped (default) | hold_settle | live_gs_60fps (future)
               "field_hz": 59.94,          # NTSC field rate
               "exposure_fields": 4,       # whole fields per exposure: 4/59.94 s = 66.7 ms (~1/15 s)
               "settle_fields": 2,         # wait after each pass change before exposing
               "hold_refreshes": 3, "settle_refreshes": 2,
               "discard_after_change": 1, "max_retries": 4, "use_hardware_trigger": False},
    "verify": {"enabled": True},
    "calibration": {"enabled": True, "reuse": True, "crt_gamma": 2.2, "apply_gamma": True,
                    "average": 2},
    "output": {"pass_pix_fmt": "gray16le", "copy_audio": True, "exr": False,
               "suffix": "_crtpasses"},
    "simulator": {"blur_sigma": 1.0, "phosphor_gamma": 2.2, "noise_sigma": 0.003,
                  "keystone": 0.04, "persistence_s": 0.0, "stale_every": 0,
                  "stale_frames": [], "drop_every": 0, "seed": 1},
    "watch": {"poll_s": 2.0, "stable_checks": 2,
              "extensions": [".mp4", ".mov", ".mkv", ".avi", ".mxf"]},
    "ui": {"width": 800, "height": 480, "preview_fps": 12,
           "preview_width": 400, "preview_height": 300,
           "crt_output": "Composite-1", "touch_output": "DSI-1",
           "crt_position": [0, 0], "touch_position": [720, 0],
           "crt_size": [720, 480], "touch_size": [800, 480],
           "overscan": {"left": 0, "right": 0, "top": 0, "bottom": 0}},
}

PATH_KEYS = set(DEFAULTS["paths"]) | {"camera.raw_dir"}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg_dir = Path.cwd()
    data: dict = {}
    if path:
        p = Path(path)
        cfg_dir = p.resolve().parent
        data = yaml.safe_load(p.read_text()) or {}
    cfg = _merge(DEFAULTS, data)
    if overrides:
        cfg = _merge(cfg, overrides)
    for key in PATH_KEYS:
        sect, _, k = key.rpartition(".")
        d = cfg[sect] if sect else cfg["paths"]
        val = Path(d[k]).expanduser()
        d[k] = str(val if val.is_absolute() else (cfg_dir / val))
    cfg["_config_dir"] = str(cfg_dir)
    return cfg
