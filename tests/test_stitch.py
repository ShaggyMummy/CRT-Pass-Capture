import numpy as np

from crtpass.calibrate import Calibration
from crtpass.layout import Layout
from crtpass.stitch import combine_rgb, extract_content, to_uint16


def test_combine_rgb_orders_channels():
    r = np.full((3, 4), 0.2, np.float32)
    g = np.full((3, 4), 0.4, np.float32)
    b = np.full((3, 4), 0.6, np.float32)
    out = combine_rgb({"B": b, "R": r, "G": g})
    assert out.shape == (3, 4, 3)
    assert np.allclose(out[0, 0], [0.2, 0.4, 0.6])


def test_to_uint16_scaling():
    v = to_uint16(np.array([[0.0, 0.5, 1.0, 2.0, -1.0]], np.float32))
    assert v.dtype == np.dtype("<u2")
    assert list(v[0]) == [0, 32768, 65535, 65535, 0]


def test_flat_field_and_gamma_correction():
    lay = Layout(64, 48)
    h, w = 48, 64
    black = np.full((h, w), 0.05, np.float32)
    white = np.full((h, w), 0.05, np.float32)
    white[:, : w // 2] += 0.8   # brighter left half (e.g. vignetting)
    white[:, w // 2:] += 0.4
    cal = Calibration(np.eye(3), black, white, crt_gamma=2.0, apply_gamma=True)
    signal = np.full((h, w), 0.25, np.float32)          # linear signal 0.25
    light = 0.05 + (white - 0.05) * signal ** 2.0  # CRT: light = signal ** gamma
    got = cal.correct(light)
    assert np.allclose(got, 0.25, atol=1e-4)


def test_extract_content_letterbox_roundtrip():
    lay = Layout()
    yy, xx = np.mgrid[0:240, 0:320]
    src = (0.5 + 0.4 * np.sin(xx / 25.0) * np.cos(yy / 30.0)).astype(np.float32)  # smooth image
    frame = lay.compose(src, None, (320, 240))
    back = extract_content(frame, lay, 320, 240)
    assert back.shape == (240, 320)
    assert np.mean(np.abs(back - src)) < 0.01


def test_fit_content_portrait():
    lay = Layout()
    x, y, w, h = lay.fit_content(1080, 1920)
    assert abs(w / h - 1080 / 1920) < 0.01
    cx, cy, cw, ch = lay.content_rect
    assert x >= cx and y >= cy and x + w <= cx + cw and y + h <= cy + ch
