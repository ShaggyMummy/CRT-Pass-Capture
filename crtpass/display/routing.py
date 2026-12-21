"""Dual-display routing for labwc (Wayland) on the Pi 3B+.

Verified layout:
  Composite-1  720×480 (or 720×240) at (0, 0)   — Curtis CRT
  DSI-1        800×480             at (720, 0) — 7" touchscreen

On a desktop or in CI the same helpers fall back to a single windowed or
headless 800×480 surface so the UI can run without Pi hardware.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass

log = logging.getLogger(__name__)

CRT_OUTPUT = "Composite-1"
TOUCH_OUTPUT = "DSI-1"
CRT_POS = (0, 0)
TOUCH_POS = (720, 0)
CRT_SIZE = (720, 480)
CRT_SIZE_240P = (720, 240)
TOUCH_SIZE = (800, 480)


@dataclass(frozen=True)
class OutputInfo:
    name: str
    width: int
    height: int
    x: int
    y: int
    refresh_hz: float | None = None


def parse_wlr_randr(text: str) -> list[OutputInfo]:
    """Parse ``wlr-randr`` output into output rectangles."""
    outputs: list[OutputInfo] = []
    current = None
    width = height = x = y = 0
    refresh = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if line and not line[0].isspace():
            if current is not None:
                outputs.append(OutputInfo(current, width, height, x, y, refresh))
            current = line.split()[0]
            width = height = x = y = 0
            refresh = None
            continue
        s = line.strip()
        if "Position:" in s:
            try:
                pos = s.split("Position:", 1)[1].strip()
                xs, ys = pos.split(",")
                x, y = int(xs), int(ys)
            except ValueError:
                pass
        if "current" in s and "Hz" in s:
            # e.g. "720x480@59.940 Hz (current)"
            try:
                mode = s.split()[0]
                wh, _, rest = mode.partition("@")
                ws, hs = wh.split("x")
                width, height = int(ws), int(hs)
                if rest:
                    refresh = float(rest.split()[0])
            except (ValueError, IndexError):
                pass
        elif "x" in s and "Hz" in s and width == 0:
            try:
                mode = s.split()[0]
                wh = mode.split("@")[0]
                ws, hs = wh.split("x")
                width, height = int(ws), int(hs)
            except (ValueError, IndexError):
                pass
    if current is not None:
        outputs.append(OutputInfo(current, width, height, x, y, refresh))
    return outputs


def list_outputs() -> list[OutputInfo]:
    """Return connected Wayland outputs when ``wlr-randr`` is available."""
    exe = shutil.which("wlr-randr")
    if not exe:
        return []
    try:
        text = subprocess.run([exe], check=True, capture_output=True, text=True, timeout=2).stdout
    except (subprocess.SubprocessError, OSError) as e:
        log.debug("wlr-randr failed: %s", e)
        return []
    return parse_wlr_randr(text)


def find_output(outputs: list[OutputInfo], name: str) -> OutputInfo | None:
    key = name.lower()
    for o in outputs:
        if o.name.lower() == key or key in o.name.lower():
            return o
    return None


def resolve_layout(cfg: dict | None = None) -> dict:
    """Pick CRT and touchscreen rectangles from live outputs or config defaults."""
    ui = (cfg or {}).get("ui", {})
    outputs = list_outputs()
    crt = find_output(outputs, ui.get("crt_output", CRT_OUTPUT))
    touch = find_output(outputs, ui.get("touch_output", TOUCH_OUTPUT))
    crt_size = tuple(ui.get("crt_size", CRT_SIZE))
    if crt and crt.width and crt.height:
        crt_size = (crt.width, crt.height)
    layout = {
        "crt_name": crt.name if crt else ui.get("crt_output", CRT_OUTPUT),
        "touch_name": touch.name if touch else ui.get("touch_output", TOUCH_OUTPUT),
        "crt_pos": (crt.x, crt.y) if crt else tuple(ui.get("crt_position", CRT_POS)),
        "touch_pos": (touch.x, touch.y) if touch else tuple(ui.get("touch_position", TOUCH_POS)),
        "crt_size": crt_size,
        "touch_size": tuple(ui.get("touch_size", TOUCH_SIZE)),
        "outputs": outputs,
        "dual": bool(crt and touch),
    }
    return layout


def apply_window_env(position: tuple[int, int], driver: str | None = None) -> None:
    """Ask SDL to place the next window at ``position`` (X11 and some Wayland stacks)."""
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"{int(position[0])},{int(position[1])}"
    if driver:
        os.environ["SDL_VIDEODRIVER"] = driver


def choose_display_mode(requested: str | None, sim: bool, headless: bool) -> str:
    """Return one of: headless, window, labwc."""
    if headless:
        return "headless"
    req = (requested or "auto").lower()
    if req in ("headless", "dummy"):
        return "headless"
    if req in ("labwc", "dual", "pi"):
        return "labwc"
    if req in ("window", "windowed", "desktop"):
        return "window"
    # auto
    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        return "headless"
    if not sim and (os.environ.get("WAYLAND_DISPLAY") or list_outputs()):
        return "labwc"
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return "window"
    return "headless"
