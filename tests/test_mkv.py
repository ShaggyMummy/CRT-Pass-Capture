import json
import subprocess
from fractions import Fraction

import numpy as np

from crtpass.cli import make_test_clip
from crtpass.writers.exr import ExrSequenceWriter
from crtpass.writers.mkv import MkvWriter


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format",
                          "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def pts(path, stream):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(stream), "-show_entries",
                          "packet=pts_time", "-of", "csv=p=0", str(path)], check=True,
                         capture_output=True, text=True).stdout
    return [float(x) for x in out.split()]


def test_mkv_track_layout(tmp_path):
    src = make_test_clip(tmp_path / "src.mkv", 30, seconds=0.5)
    w = MkvWriter(tmp_path / "out.mkv", 64, 48, Fraction(30), ["R", "G", "B"], str(src),
                  work_dir=tmp_path)
    rng = np.random.default_rng(1)
    frames = []
    for i in range(15):
        p = {n: rng.random((48, 64)).astype(np.float32) for n in "RGB"}
        frames.append(p)
        w.write_frame(p, np.stack([p["R"], p["G"], p["B"]], -1))
    out = w.close()

    info = probe(out)
    streams = info["streams"]
    vids = [s for s in streams if s["codec_type"] == "video"]
    auds = [s for s in streams if s["codec_type"] == "audio"]
    assert len(streams) == 5 and len(vids) == 4 and len(auds) == 1
    assert [s.get("tags", {}).get("title") for s in vids] == ["Composite", "R", "G", "B"]
    assert vids[0]["pix_fmt"] == "gbrp16le"
    assert all(s["pix_fmt"] == "gray16le" for s in vids[1:])
    assert all(s["codec_name"] == "ffv1" for s in vids)
    assert all(int(s["nb_read_frames"]) == 15 for s in vids)
    assert all(s["r_frame_rate"] == "30/1" for s in vids)
    assert auds[0]["codec_name"] == "pcm_s16le"
    src_dur = float(probe(src)["format"]["duration"])
    assert abs(float(info["format"]["duration"]) - src_dur) < 0.01
    # identical timestamps on every video track
    ref = pts(out, 0)
    for s in (1, 2, 3):
        assert pts(out, s) == ref

    # lossless: decoded R track equals what was written (16-bit rounding only)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-map", "0:v:1", "-f", "rawvideo",
                          "-pix_fmt", "gray16le", "-"], check=True, capture_output=True).stdout
    dec = np.frombuffer(raw, "<u2").reshape(15, 48, 64) / 65535.0
    exp = np.stack([f["R"] for f in frames])
    assert np.max(np.abs(dec - exp)) < 2e-5


def test_mkv_without_audio(tmp_path):
    src = make_test_clip(tmp_path / "src.mkv", 24, seconds=0.25, audio=False)
    w = MkvWriter(tmp_path / "out.mkv", 32, 24, Fraction(24), ["R", "G", "B"], str(src),
                  work_dir=tmp_path)
    p = {n: np.zeros((24, 32), np.float32) for n in "RGB"}
    for _ in range(6):
        w.write_frame(p, np.zeros((24, 32, 3), np.float32))
    streams = probe(w.close())["streams"]
    assert [s["codec_type"] for s in streams] == ["video"] * 4


def test_exr_sequence(tmp_path):
    exr = ExrSequenceWriter(tmp_path / "exr", 32, 24, ["R", "G", "B"])
    p = {n: np.full((24, 32), 0.5, np.float32) for n in "RGB"}
    exr.write_frame(p, np.stack([p["R"], p["G"], p["B"]], -1))
    exr.close()
    s = probe(tmp_path / "exr" / "composite" / "composite_000001.exr")["streams"][0]
    assert s["codec_name"] == "exr" and s["pix_fmt"] == "gbrpf32le"
    s = probe(tmp_path / "exr" / "G" / "G_000001.exr")["streams"][0]
    assert s["pix_fmt"] == "grayf32le"
