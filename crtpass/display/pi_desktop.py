"""Idempotent Raspberry Pi desktop setup for the 7-inch touchscreen appliance.

Makes ``DSI-1`` the primary display, keeps ``Composite-1`` as the CRT output,
pins the Pi panel to the touchscreen, and installs a one-tap launcher.
Non-empty config files are backed up once before the first edit.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

from .labwc import RC_XML

KANSHI_CONFIG = """# CRT-Pass: DSI-1 is the primary touchscreen; Composite-1 is the CRT.
# Modes are omitted so each output keeps its preferred mode
# (DSI-1 800x480, Composite-1 720x480).
profile {
    output DSI-1 enable position 0,0
    output Composite-1 enable position 800,0
}
"""

AUTOSTART_MARK = "# CRT-Pass display layout"
AUTOSTART_CMD = "wlr-randr --output DSI-1 --pos 0,0 --output Composite-1 --pos 800,0"

PANEL_TEXT = "[panel]\nmonitor=DSI-1\n"

PCMANFM_COMPOSITE = """[*]
folder=
wallpaper_mode=color
desktop_bg=#000000
desktop_fg=#000000
show_documents=0
show_trash=0
show_mounts=0
"""


def pcmanfm_dsi_conf(home: Path, existing: str | None = None) -> str:
    """DSI desktop items. Keep an existing wallpaper; only pin folder and trash.

    A missing file gets the folder and trash keys only, so setup does not
    replace a wallpaper that pcmanfm already stores elsewhere.
    """
    desktop = home / "Desktop"
    updates = {"folder": str(desktop), "show_trash": "1"}
    if not existing or not existing.strip():
        return "[*]\n" + "".join(f"{key}={value}\n" for key, value in updates.items())
    lines = existing.splitlines()
    if not any(line.strip() == "[*]" for line in lines):
        lines = ["[*]", *lines]
    out: list[str] = []
    seen = {key: False for key in updates}
    in_star = False

    def flush_missing() -> None:
        for key, value in updates.items():
            if not seen[key]:
                out.append(f"{key}={value}")
                seen[key] = True

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_star:
                flush_missing()
            in_star = stripped == "[*]"
            out.append(line)
            continue
        if in_star and "=" in stripped and not stripped.startswith("#"):
            key = stripped.split("=", 1)[0].strip()
            if key in updates:
                out.append(f"{key}={updates[key]}")
                seen[key] = True
                continue
        out.append(line)
    if in_star:
        flush_missing()
    return "\n".join(out).rstrip() + "\n"

SQUEEKBOARD_HIDDEN = """[Desktop Entry]
Type=Application
Name=Squeekboard
Comment=Disabled by CRT-Pass so the on-screen keyboard stays off the CRT
Hidden=true
X-GNOME-Autostart-enabled=false
"""

DESKTOP_NAME = "CRT-Pass-Capture.desktop"
APP_DESKTOP_NAME = "crt-pass-capture.desktop"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _home(home: str | Path | None = None) -> Path:
    if home is not None:
        return Path(home)
    return Path(os.environ.get("HOME") or Path.home())


def backup_once(path: Path) -> Path | None:
    """Copy a non-empty ``path`` to ``path.crtpass.bak`` the first time we edit it."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    bak = path.with_name(path.name + ".crtpass.bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    return bak


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        backup_once(path)
        path.write_text(text)
    return path


def install_kanshi(home: Path) -> Path:
    return _write(home / ".config" / "kanshi" / "config", KANSHI_CONFIG)


def _panel_text(path: Path) -> str:
    if not path.exists() or path.stat().st_size == 0:
        return PANEL_TEXT
    lines = path.read_text().splitlines()
    if not any(line.strip().startswith("[") for line in lines):
        lines.insert(0, "[panel]")
    out = []
    seen = False
    in_panel = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_panel and not seen:
                out.append("monitor=DSI-1")
                seen = True
            in_panel = stripped.lower() == "[panel]"
            out.append(line)
            continue
        if in_panel and stripped.lower().startswith("monitor="):
            out.append("monitor=DSI-1")
            seen = True
            continue
        out.append(line)
    if not seen:
        if not any(l.strip().lower() == "[panel]" for l in out):
            out.insert(0, "[panel]")
        final = []
        inserted = False
        for line in out:
            final.append(line)
            if not inserted and line.strip().lower() == "[panel]":
                final.append("monitor=DSI-1")
                inserted = True
        out = final
    return "\n".join(out).rstrip() + "\n"


def install_panel(home: Path) -> dict[str, Path]:
    """Write both the trixie panel path and the legacy fallback."""
    paths = {
        "panel": home / ".config" / "wf-panel-pi" / "wf-panel-pi.ini",
        "panel_legacy": home / ".config" / "wf-panel-pi.ini",
    }
    written = {}
    for key, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        text = _panel_text(path)
        if not path.exists() or path.read_text() != text:
            backup_once(path)
            path.write_text(text)
        written[key] = path
    return written


def install_labwc(home: Path) -> Path:
    return _write(home / ".config" / "labwc" / "rc.xml", RC_XML)


def install_labwc_autostart(home: Path) -> Path:
    path = home / ".config" / "labwc" / "autostart"
    path.parent.mkdir(parents=True, exist_ok=True)
    backup_once(path)
    existing = path.read_text() if path.exists() else "#!/bin/sh\n"
    if AUTOSTART_MARK not in existing:
        if existing and not existing.endswith("\n"):
            existing += "\n"
        existing += f"{AUTOSTART_MARK}\n{AUTOSTART_CMD} &\n"
    path.write_text(existing)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def install_pcmanfm(home: Path) -> dict[str, Path]:
    """Write trixie ``default`` profile and legacy ``LXDE-pi`` profile."""
    written = {}
    for profile in ("default", "LXDE-pi"):
        base = home / ".config" / "pcmanfm" / profile
        written[f"pcmanfm_{profile}_composite"] = _write(
            base / "desktop-items-Composite-1.conf", PCMANFM_COMPOSITE)
        dsi_path = base / "desktop-items-DSI-1.conf"
        existing = dsi_path.read_text() if dsi_path.exists() else None
        written[f"pcmanfm_{profile}_dsi"] = _write(
            dsi_path, pcmanfm_dsi_conf(home, existing))
    return written


def install_squeekboard_block(home: Path, apply_live: bool = False) -> Path:
    path = _write(home / ".config" / "autostart" / "squeekboard.desktop", SQUEEKBOARD_HIDDEN)
    if apply_live:
        if shutil.which("gsettings"):
            subprocess.run(
                ["gsettings", "set", "org.gnome.desktop.a11y.applications",
                 "screen-keyboard-enabled", "false"],
                check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["pkill", "-x", "squeekboard"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path


def desktop_entry(root: Path) -> str:
    launch = root / "scripts" / "launch-ui.sh"
    icon = (root / "docs" / "ui" / "crt-pass-capture.png").resolve()
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=CRT-Pass Capture\n"
        "Comment=CRT capture touchscreen UI\n"
        f"Exec={launch}\n"
        f"Icon={icon}\n"
        "Terminal=false\n"
        "Categories=AudioVideo;\n"
        "StartupNotify=false\n"
    )


def install_launchers(home: Path, root: Path | None = None) -> dict[str, Path]:
    root = Path(root) if root else repo_root()
    text = desktop_entry(root)
    desktop = home / "Desktop" / DESKTOP_NAME
    apps = home / ".local" / "share" / "applications" / APP_DESKTOP_NAME
    for path in (desktop, apps):
        path.parent.mkdir(parents=True, exist_ok=True)
        backup_once(path)
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    launch = root / "scripts" / "launch-ui.sh"
    if launch.exists():
        launch.chmod(launch.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return {"desktop": desktop, "applications": apps, "launcher": launch}


def install_pi_desktop(home: str | Path | None = None, root: str | Path | None = None,
                       apply_live: bool = False) -> dict:
    """Install display, panel, desktop and launcher files. Safe to run twice."""
    home_path = _home(home)
    root_path = Path(root) if root else repo_root()
    result = {
        "kanshi": str(install_kanshi(home_path)),
        "labwc": str(install_labwc(home_path)),
        "autostart": str(install_labwc_autostart(home_path)),
        "squeekboard": str(install_squeekboard_block(home_path, apply_live=apply_live)),
    }
    result.update({k: str(v) for k, v in install_panel(home_path).items()})
    result.update({k: str(v) for k, v in install_pcmanfm(home_path).items()})
    result.update({k: str(v) for k, v in install_launchers(home_path, root_path).items()})
    return result
