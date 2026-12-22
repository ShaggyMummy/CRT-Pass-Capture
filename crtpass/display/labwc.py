"""labwc (Wayland) dual-output helpers for the Pi 3B+ touch UI.

Wayland compositors ignore ``SDL_VIDEO_WINDOW_POS``, and ``pygame.display``
owns a single window. The UI therefore opens two ``pygame._sdl2.video.Window``
surfaces with stable titles and ships labwc ``windowRule`` entries that
``MoveToOutput`` + fullscreen each title onto ``Composite-1`` or ``DSI-1``.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

CRT_TITLE = "CRT-Pass Composite-1"
UI_TITLE = "CRT-Pass DSI-1"
APP_ID_HINT = "crtpass"

RC_XML = """<?xml version="1.0"?>
<labwc_config>
  <!-- CRT-Pass dual-display rules. Merge into ~/.config/labwc/rc.xml
       and reload with: kill -HUP $(pidof labwc) -->
  <!-- Keep the 7-inch panel touch mapped to the touchscreen output. -->
  <touch mapToOutput="DSI-1"/>
  <windowRules>
    <windowRule title="CRT-Pass Composite-1" serverDecoration="no"
                skipTaskbar="yes" skipWindowSwitcher="yes">
      <action name="MoveToOutput" output="Composite-1"/>
      <action name="SetFullscreen"/>
      <action name="HideCursor"/>
    </windowRule>
    <windowRule title="CRT-Pass DSI-1" serverDecoration="no"
                skipTaskbar="yes" skipWindowSwitcher="yes">
      <action name="MoveToOutput" output="DSI-1"/>
      <action name="SetFullscreen"/>
    </windowRule>
    <!-- Keep the on-screen keyboard off the CRT. -->
    <windowRule identifier="squeekboard" title="*">
      <action name="MoveToOutput" output="DSI-1"/>
    </windowRule>
  </windowRules>
</labwc_config>
"""

SETUP_TEXT = """CRT-Pass labwc dual-display setup (Pi 3B+)

1. One-time touchscreen appliance setup (backs up existing configs):
     python -m crtpass ui --labwc-setup
   This makes DSI-1 the primary display at 0,0, puts the panel on DSI-1,
   installs the desktop / menu launcher, and keeps Composite-1 at 720x480.

2. Confirm outputs after reload:
     wlr-randr
   Expect DSI-1 at 0,0 (800x480) and Composite-1 at 800,0 (720x480 or 720x240).

   Or copy docs/labwc-rc.xml into ~/.config/labwc/rc.xml.

3. squeekboard is a layer-shell surface, so a labwc window rule cannot move it.
   Setup hides its autostart entry, and scripts/launch-ui.sh stops it.
   If the keyboard still appears: raspi-config nonint do_osk 1

4. Launch from a terminal on the labwc session:
     python -m crtpass ui -c config.pi.example.yaml --display labwc --input inbox/clip.mov

The UI opens two borderless SDL windows titled
  "CRT-Pass Composite-1"  and  "CRT-Pass DSI-1".
labwc matches those titles, moves each window to the named output, and
fullscreens them so Composite-1 shows the pattern instead of the wallpaper.
"""


def prepare_wayland_env() -> None:
    """Ask SDL to speak Wayland and advertise a stable app id."""
    os.environ.setdefault("SDL_VIDEODRIVER", "wayland")
    os.environ.setdefault("SDL_VIDEO_WAYLAND_WMCLASS", APP_ID_HINT)
    # SDL 2.0.22+ also honours this hint for the xdg app_id.
    os.environ.setdefault("SDL_APP_ID", APP_ID_HINT)


def sdl_display_index_for_output(output_name: str, outputs) -> int | None:
    """Best-effort SDL display index for a named Wayland output.

    SDL enumerates displays in compositor order, which usually matches
    ``wlr-randr`` order. Returns None when the name is not found.
    """
    key = output_name.lower()
    for i, out in enumerate(outputs or []):
        name = getattr(out, "name", str(out)).lower()
        if name == key or key in name:
            return i
    return None


def write_rc_xml(path: str | Path | None = None) -> Path:
    """Write the labwc window-rule file. Default: ./docs is not used; cwd/labwc-rc.xml."""
    dest = Path(path) if path else Path.cwd() / "labwc-rc.xml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(RC_XML)
    return dest


def install_user_rc(path: str | Path | None = None) -> Path:
    """Install rules to ~/.config/labwc/rc.xml when that file does not exist.

    If rc.xml already exists, write a sibling ``crtpass-rc.xml`` and tell the
    caller to merge, so we never clobber a hand-edited compositor config.
    """
    dest = Path(path) if path else Path.home() / ".config" / "labwc" / "rc.xml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        sidecar = dest.with_name("crtpass-rc.xml")
        sidecar.write_text(RC_XML)
        log.info("existing %s left unchanged; wrote %s", dest, sidecar)
        return sidecar
    dest.write_text(RC_XML)
    log.info("wrote %s", dest)
    return dest
