"""Idempotent Raspberry Pi desktop setup for the 7-inch touchscreen appliance.

Makes ``DSI-1`` the primary display, keeps ``Composite-1`` as the CRT output,
pins the Pi panel to the touchscreen, and installs a one-tap launcher.
Existing config files are backed up once before the first edit.
"""
from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

from .labwc import RC_XML

KANSHI_CONFIG = """# CRT-Pass: DSI-1 is the primary touchscreen; Composite-1 is the CRT.
profile {
    output DSI-1 enable position 0,0 mode 800x480
    output Composite-1 enable position 800,0 mode 720x480
}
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
    """Copy ``path`` to ``path.crtpass.bak`` the first time we edit it."""
    if not path.exists():
        return None
    bak = path.with_name(path.name + ".crtpass.bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    return bak


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    backup_once(path)
    path.write_text(text)
    return path


def install_kanshi(home: Path) -> Path:
    return _write(home / ".config" / "kanshi" / "config", KANSHI_CONFIG)


def install_panel(home: Path) -> Path:
    path = home / ".config" / "wf-panel-pi.ini"
    backup_once(path)
    lines = path.read_text().splitlines() if path.exists() else ["[panel]"]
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
        # insert after [panel]
        inserted = False
        final = []
        for line in out:
            final.append(line)
            if not inserted and line.strip().lower() == "[panel]":
                final.append("monitor=DSI-1")
                inserted = True
        out = final
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out).rstrip() + "\n")
    return path


def install_labwc(home: Path) -> Path:
    return _write(home / ".config" / "labwc" / "rc.xml", RC_XML)


def desktop_entry(root: Path) -> str:
    launch = root / "scripts" / "launch-ui.sh"
    icon = root / "docs" / "ui" / "crt-pass-capture.svg"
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


def install_pi_desktop(home: str | Path | None = None, root: str | Path | None = None) -> dict:
    """Install kanshi, panel, labwc rules and launchers. Safe to run twice."""
    home_path = _home(home)
    root_path = Path(root) if root else repo_root()
    result = {
        "kanshi": str(install_kanshi(home_path)),
        "panel": str(install_panel(home_path)),
        "labwc": str(install_labwc(home_path)),
    }
    result.update({k: str(v) for k, v in install_launchers(home_path, root_path).items()})
    return result
