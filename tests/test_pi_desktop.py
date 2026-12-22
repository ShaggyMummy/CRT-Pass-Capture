"""Desktop installer tests use a temporary HOME and never touch the real one."""
from pathlib import Path

from crtpass.display.pi_desktop import (KANSHI_CONFIG, install_pi_desktop)


def test_install_pi_desktop_is_idempotent(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    # seed existing configs so the installer must back them up once
    kanshi = home / ".config" / "kanshi" / "config"
    kanshi.parent.mkdir(parents=True)
    kanshi.write_text("old-kanshi\n")
    panel = home / ".config" / "wf-panel-pi.ini"
    panel.parent.mkdir(parents=True, exist_ok=True)
    panel.write_text("[panel]\nmonitor=Composite-1\nposition=top\n")
    rc = home / ".config" / "labwc" / "rc.xml"
    rc.parent.mkdir(parents=True)
    rc.write_text("<labwc_config/>\n")

    root = Path(__file__).resolve().parents[1]
    first = install_pi_desktop(home=home, root=root)
    second = install_pi_desktop(home=home, root=root)
    assert first == second

    text = kanshi.read_text()
    assert "DSI-1" in text and "position 0,0" in text
    assert "Composite-1" in text and "720x480" in text
    assert kanshi.with_name("config.crtpass.bak").read_text() == "old-kanshi\n"

    panel_text = panel.read_text()
    assert "monitor=DSI-1" in panel_text
    assert "monitor=Composite-1" not in panel_text
    assert "position=top" in panel_text

    rc_text = rc.read_text()
    assert 'output="Composite-1"' in rc_text
    assert 'output="DSI-1"' in rc_text
    assert "squeekboard" in rc_text
    assert 'mapToOutput="DSI-1"' in rc_text

    desktop = home / "Desktop" / "CRT-Pass-Capture.desktop"
    apps = home / ".local" / "share" / "applications" / "crt-pass-capture.desktop"
    assert desktop.exists() and apps.exists()
    assert desktop.stat().st_mode & 0o111
    body = desktop.read_text()
    assert "launch-ui.sh" in body
    assert "crt-pass-capture.svg" in body
    assert (root / "scripts" / "launch-ui.sh").exists()
    assert KANSHI_CONFIG.splitlines()[1].startswith("profile")
