"""Desktop installer tests use a temporary HOME and never touch the real one."""
from pathlib import Path

from crtpass.display.pi_desktop import install_pi_desktop


def test_install_pi_desktop_is_idempotent(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    kanshi = home / ".config" / "kanshi" / "config"
    kanshi.parent.mkdir(parents=True)
    kanshi.write_text("old-kanshi\n")
    panel = home / ".config" / "wf-panel-pi" / "wf-panel-pi.ini"
    panel.parent.mkdir(parents=True)
    panel.write_text("")  # trixie empty file: do not back up
    legacy = home / ".config" / "wf-panel-pi.ini"
    legacy.write_text("[panel]\nmonitor=Composite-1\nposition=top\n")
    rc = home / ".config" / "labwc" / "rc.xml"
    rc.parent.mkdir(parents=True)
    rc.write_text("<labwc_config/>\n")
    autostart = home / ".config" / "labwc" / "autostart"
    autostart.write_text("#!/bin/sh\n")

    root = Path(__file__).resolve().parents[1]
    first = install_pi_desktop(home=home, root=root, apply_live=False)
    second = install_pi_desktop(home=home, root=root, apply_live=False)
    assert first == second

    text = kanshi.read_text()
    assert "output DSI-1 enable position 0,0" in text
    assert "output Composite-1 enable position 800,0" in text
    assert "mode 800x480" not in text and "mode 720x480" not in text
    assert kanshi.with_name("config.crtpass.bak").read_text() == "old-kanshi\n"

    assert panel.read_text() == "[panel]\nmonitor=DSI-1\n"
    assert not panel.with_name("wf-panel-pi.ini.crtpass.bak").exists()
    legacy_text = legacy.read_text()
    assert "monitor=DSI-1" in legacy_text
    assert "monitor=Composite-1" not in legacy_text
    assert "position=top" in legacy_text
    assert legacy.with_name("wf-panel-pi.ini.crtpass.bak").exists()

    auto = autostart.read_text()
    assert auto.count("wlr-randr --output DSI-1 --pos 0,0 --output Composite-1 --pos 800,0") == 1

    for profile in ("default", "LXDE-pi"):
        composite = (home / ".config" / "pcmanfm" / profile / "desktop-items-Composite-1.conf").read_text()
        assert "folder=\n" in composite or composite.splitlines()[1] == "folder="
        assert "wallpaper_mode=color" in composite
        assert "desktop_bg=#000000" in composite
        assert "show_documents=0" in composite
        assert "show_trash=0" in composite
        assert "show_mounts=0" in composite
        dsi = (home / ".config" / "pcmanfm" / profile / "desktop-items-DSI-1.conf").read_text()
        assert f"folder={home / 'Desktop'}" in dsi
        assert "show_trash=1" in dsi
        assert "wallpaper_mode=color" not in dsi
        assert "show_trash=0" in composite

    hidden = (home / ".config" / "autostart" / "squeekboard.desktop").read_text()
    assert "Hidden=true" in hidden

    rc_text = rc.read_text()
    assert 'output="Composite-1"' in rc_text
    assert 'output="DSI-1"' in rc_text
    assert 'mapToOutput="DSI-1"' in rc_text
    assert "SetFullscreen" not in rc_text
    assert "MoveToOutput" in rc_text

    desktop = home / "Desktop" / "CRT-Pass-Capture.desktop"
    apps = home / ".local" / "share" / "applications" / "crt-pass-capture.desktop"
    assert desktop.exists() and apps.exists()
    assert desktop.stat().st_mode & 0o111
    desktop_text = desktop.read_text()
    assert "launch-ui.sh" in desktop_text
    icon_line = next(line for line in desktop_text.splitlines() if line.startswith("Icon="))
    icon = Path(icon_line.split("=", 1)[1])
    assert icon.is_absolute() and icon.is_file() and icon.suffix == ".png"
    assert icon.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    launch = (root / "scripts" / "launch-ui.sh").read_text()
    assert "pkill -x squeekboard" in launch


def test_labwc_setup_preserves_existing_dsi_wallpaper(tmp_path):
    home = tmp_path / "home"
    dsi = home / ".config" / "pcmanfm" / "default" / "desktop-items-DSI-1.conf"
    dsi.parent.mkdir(parents=True)
    dsi.write_text(
        "[*]\n"
        "wallpaper=/home/rpicam/Pictures/bench.png\n"
        "wallpaper_mode=crop\n"
        "desktop_bg=#224466\n"
        "desktop_fg=#f0f0f0\n"
        "folder=/tmp/old\n"
        "show_trash=0\n"
    )
    root = Path(__file__).resolve().parents[1]
    install_pi_desktop(home=home, root=root, apply_live=False)
    text = dsi.read_text()
    assert "wallpaper=/home/rpicam/Pictures/bench.png" in text
    assert "wallpaper_mode=crop" in text
    assert "desktop_bg=#224466" in text
    assert "desktop_fg=#f0f0f0" in text
    assert f"folder={home / 'Desktop'}" in text
    assert "show_trash=1" in text
    assert "folder=/tmp/old" not in text
    composite = (home / ".config" / "pcmanfm" / "default" / "desktop-items-Composite-1.conf").read_text()
    assert "desktop_bg=#000000" in composite
    assert "folder=\n" in composite or "folder=" in composite.splitlines()
    assert "show_trash=0" in composite
