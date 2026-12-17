import json
import subprocess

import numpy as np
import pytest

from crtpass.cli import make_test_clip
from crtpass.config import load_config
from crtpass.pipeline import Pipeline
from crtpass.watcher import Watcher


def decode(path, m, fmt, w, h):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", m, "-f", "rawvideo",
                          "-pix_fmt", fmt, "-"], check=True, capture_output=True).stdout
    dt = "<u2" if "16" in fmt or "48" in fmt else np.uint8
    a = np.frombuffer(raw, dt).astype(np.float32) / (65535 if dt == "<u2" else 255)
    return a.reshape(-1, h, w, 3) if fmt.startswith("rgb") else a.reshape(-1, h, w)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1 / mse)


def cfg_for(tmp_path, **sim):
    return load_config(None, {
        "paths": {"inbox": str(tmp_path / "inbox"), "outbox": str(tmp_path / "outbox"),
                  "work": str(tmp_path / "work"), "done": str(tmp_path / "inbox/done"),
                  "failed": str(tmp_path / "inbox/failed"),
                  "calibration": str(tmp_path / "work/calibration.npz")},
        "simulator": sim,
    })


def check_output(src, out, fps, n):
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams",
                                      "-show_format", "-of", "json", str(out)], check=True,
                                     capture_output=True, text=True).stdout)
    vids = [s for s in info["streams"] if s["codec_type"] == "video"]
    assert [s["tags"]["title"] for s in vids] == ["Composite", "R", "G", "B"]
    assert all(int(s["nb_read_frames"]) == n for s in vids)
    assert all(s["r_frame_rate"] == f"{fps}/1" for s in vids)
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    src_info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_format", "-of", "json",
                                          str(src)], check=True, capture_output=True, text=True).stdout)
    assert abs(float(info["format"]["duration"]) - float(src_info["format"]["duration"])) < 0.01


@pytest.mark.parametrize("fps", [24, 30])
def test_simulator_end_to_end(tmp_path, fps):
    src = make_test_clip(tmp_path / f"clip{fps}.mkv", fps, seconds=0.5)
    n = fps // 2
    pipe = Pipeline(cfg_for(tmp_path))
    try:
        res = pipe.process(src)
    finally:
        pipe.close()
    assert res.frames == n
    assert res.stats.verify_failures == 0
    check_output(src, res.output, fps, n)
    s = decode(src, "0:v:0", "rgb24", 320, 240)
    o = decode(res.output, "0:v:0", "rgb48le", 320, 240)
    assert psnr(s, o) > 18  # blur softens edges; flat areas are close
    # each pass track matches its source channel
    for i, name in enumerate("RGB"):
        t = decode(res.output, f"0:v:{i + 1}", "gray16le", 320, 240)
        assert psnr(s[..., i], t) > 18, name


def test_stale_frames_are_caught_and_retried(tmp_path):
    src = make_test_clip(tmp_path / "clip.mkv", 24, seconds=0.5)
    pipe = Pipeline(cfg_for(tmp_path, stale_every=5))
    try:
        res = pipe.process(src)
    finally:
        pipe.close()
    assert pipe.camera.stale_injected > 0
    assert res.stats.verify_failures > 0
    assert res.stats.retries >= res.stats.verify_failures
    check_output(src, res.output, 24, 12)
    s = decode(src, "0:v:0", "rgb24", 320, 240)
    o = decode(res.output, "0:v:0", "rgb48le", 320, 240)
    assert psnr(s, o) > 18  # no mislabeled pass leaked into the output


def test_dropped_camera_frames(tmp_path):
    src = make_test_clip(tmp_path / "clip.mkv", 30, seconds=0.4)
    pipe = Pipeline(cfg_for(tmp_path, drop_every=3))
    try:
        res = pipe.process(src)
    finally:
        pipe.close()
    assert pipe.camera.dropped_injected > 0
    check_output(src, res.output, 30, 12)


def test_watcher_processes_inbox(tmp_path):
    cfg = cfg_for(tmp_path)
    w = Watcher(cfg)
    src = make_test_clip(w.inbox / "clip.mkv", 24, seconds=0.25)
    outs = []
    for _ in range(w.stable_checks + 1):
        outs += w.process_ready()
    if w.pipeline:
        w.pipeline.close()
    assert len(outs) == 1 and outs[0].exists()
    assert not src.exists() and (w.done / "clip.mkv").exists()
