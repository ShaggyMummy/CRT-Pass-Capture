"""Command line interface: crtpass run | watch | calibrate | demo | ui"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from .config import load_config


def _log(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def make_test_clip(path: Path, fps: int, seconds: float = 1.0, audio: bool = True) -> Path:
    """Generate a short test clip with ffmpeg lavfi (testsrc + sine)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
           "-i", f"testsrc=size=320x240:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}",
                "-c:a", "pcm_s16le", "-shortest"]
    cmd += ["-c:v", "ffv1", str(path)]
    subprocess.run(cmd, check=True)
    return path


def probe_summary(path: str) -> str:
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                          "stream=index,codec_type,codec_name,pix_fmt,width,height,r_frame_rate,"
                          "nb_read_frames,duration,sample_rate,channels:stream_tags=title",
                          "-of", "json", path], check=True, capture_output=True, text=True).stdout
    lines = []
    for s in json.loads(out)["streams"]:
        tag = s.get("tags", {}).get("title", "")
        if s["codec_type"] == "video":
            lines.append(f"  stream {s['index']}: video {s['codec_name']} {s.get('pix_fmt')} "
                         f"{s['width']}x{s['height']} {s['r_frame_rate']} fps "
                         f"frames={s.get('nb_read_frames')} dur={s.get('duration')} title={tag!r}")
        else:
            lines.append(f"  stream {s['index']}: {s['codec_type']} {s['codec_name']} "
                         f"{s.get('sample_rate', '')}Hz ch={s.get('channels', '')} dur={s.get('duration')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="crtpass", description="CRT color-pass capture")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process one video file")
    r.add_argument("input")
    r.add_argument("-c", "--config")
    r.add_argument("-o", "--output")
    r.add_argument("--exr", action="store_true", help="also export an EXR sequence")

    w = sub.add_parser("watch", help="watch the inbox folder")
    w.add_argument("-c", "--config")
    w.add_argument("--once", action="store_true", help="scan a few times then exit")

    c = sub.add_parser("calibrate", help="capture white/black fields and save calibration")
    c.add_argument("-c", "--config")

    d = sub.add_parser("demo", help="generate test clips and run them through the simulator")
    d.add_argument("-c", "--config")
    d.add_argument("--out", default="demo_out")
    d.add_argument("--fps", type=int, nargs="+", default=[24, 30])
    d.add_argument("--stale-every", type=int, default=0,
                   help="inject a stale camera frame every N captures")

    u = sub.add_parser("ui", help="800x480 DSI touchscreen: align, calibrate, tone, batch monitor")
    u.add_argument("-c", "--config")
    u.add_argument("--sim", action="store_true", help="force simulator display and camera")
    u.add_argument("--display", default="auto",
                   help="auto | labwc | window | headless")
    u.add_argument("--headless", action="store_true", help="SDL dummy driver, no visible windows")
    u.add_argument("--input", help="source video for the RUN tab")
    u.add_argument("--screenshot", help="write 800x480 tab PNGs to this directory and exit")
    u.add_argument("--frames", type=int, default=None, help="exit after N UI frames (tests)")
    u.add_argument("--labwc-setup", action="store_true",
                   help="print labwc dual-display setup and install window rules")
    u.add_argument("--install-desktop", action="store_true",
                   help="make DSI-1 primary and install the touchscreen launcher")

    a = ap.parse_args(argv)
    _log(a.verbose)

    if a.cmd == "run":
        from .pipeline import Pipeline
        cfg = load_config(a.config, {"output": {"exr": True}} if a.exr else None)
        pipe = Pipeline(cfg)
        try:
            res = pipe.process(a.input, a.output)
        finally:
            pipe.close()
        print(f"wrote {res.output}: {res.frames} frames; verify failures "
              f"{res.stats.verify_failures}, retries {res.stats.retries}")
        print(probe_summary(res.output))
        return 0

    if a.cmd == "watch":
        from .watcher import Watcher
        cfg = load_config(a.config)
        wch = Watcher(cfg)
        if a.once:
            for _ in range(wch.stable_checks + 1):
                wch.process_ready()
            if wch.pipeline:
                wch.pipeline.close()
        else:
            wch.run()
        return 0

    if a.cmd == "calibrate":
        from .pipeline import Pipeline
        pipe = Pipeline(load_config(a.config))
        try:
            pipe.ensure_calibration(force=True)
        finally:
            pipe.close()
        print(f"calibration saved to {pipe.cfg['paths']['calibration']}")
        return 0

    if a.cmd == "demo":
        from .pipeline import Pipeline
        out = Path(a.out).resolve()
        over = {"backend": {"display": "simulator", "camera": "simulator"},
                "paths": {"work": str(out / "work"), "outbox": str(out / "outbox"),
                          "calibration": str(out / "work" / "calibration.npz")},
                "simulator": {"stale_every": a.stale_every}}
        cfg = load_config(a.config, over)
        for fps in a.fps:
            clip = make_test_clip(out / "input" / f"testsrc_{fps}fps.mkv", fps)
            pipe = Pipeline(cfg)
            try:
                res = pipe.process(clip)
            finally:
                pipe.close()
            s = res.stats
            print(f"\n{clip.name} -> {res.output}")
            print(f"  {res.frames} source frames, {s.captures} kept captures, {s.discarded} discarded, "
                  f"{s.verify_failures} verify failures, {s.retries} retries, {res.seconds:.1f}s wall")
            cam = pipe.camera
            if hasattr(cam, "stale_injected"):
                print(f"  simulator injected {cam.stale_injected} stale and "
                      f"{cam.dropped_injected} dropped frames")
            print(probe_summary(res.output))
        return 0

    if a.cmd == "ui":
        if a.labwc_setup or a.install_desktop:
            from .display.labwc import SETUP_TEXT
            from .display.pi_desktop import install_pi_desktop
            print(SETUP_TEXT)
            installed = install_pi_desktop(apply_live=True)
            for key, path in installed.items():
                print(f"{key}: {path}")
            return 0
        over = {}
        if a.sim:
            over = {"backend": {"display": "simulator", "camera": "simulator"}}
        cfg = load_config(a.config, over or None)
        from .ui.app import run_ui
        return run_ui(cfg, sim=a.sim, display=a.display, headless=a.headless or bool(a.screenshot),
                      input_path=a.input, screenshot_dir=a.screenshot, frames=a.frames)
    return 1


if __name__ == "__main__":
    sys.exit(main())
