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
               "analogue_gain": 1.0, "colour_gains": [1.0, 1.0], "lens_position": 0.0},
    "passes": {"sequence": ["R", "G", "B"]},
    "timing": {"strategy": "hold_settle", "hold_refreshes": 3, "settle_refreshes": 2,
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
}

PATH_KEYS = set(DEFAULTS["paths"])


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
        val = Path(cfg["paths"][key]).expanduser()
        cfg["paths"][key] = str(val if val.is_absolute() else (cfg_dir / val))
    cfg["_config_dir"] = str(cfg_dir)
    return cfg
