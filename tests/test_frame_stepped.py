
import numpy as np
import pytest

from crtpass.cli import make_test_clip
from crtpass.config import load_config
from crtpass.pipeline import Pipeline
from crtpass.strategy import FrameSteppedStrategy, make_strategy
from test_e2e_sim import cfg_for, decode, psnr, check_output


def test_default_strategy_is_frame_stepped():
    cfg = load_config(None)
    assert cfg["timing"]["strategy"] == "frame_stepped"
    assert cfg["timing"]["exposure_fields"] == 4


def test_exposure_is_whole_fields(tmp_path):
    pipe = Pipeline(cfg_for(tmp_path))
    try:
        st = pipe.strategy
        assert isinstance(st, FrameSteppedStrategy)
        assert st.exposure_s == pytest.approx(4 / 59.94)
        assert st.exposure_s == pytest.approx(1 / 15, abs=0.001)  # ~1/15 s
        assert pipe.camera.exposure_override_s == pytest.approx(4 / 59.94)
        six = FrameSteppedStrategy(pipe.display, pipe.camera, pipe.clock, exposure_fields=6)
        assert six.exposure_s == pytest.approx(6 / 59.94)  # ~1/10 s
        with pytest.raises(ValueError):
            FrameSteppedStrategy(pipe.display, pipe.camera, pipe.clock, exposure_fields=0)
    finally:
        pipe.close()


def test_future_live_strategy_not_implemented():
    with pytest.raises(NotImplementedError):
        make_strategy("live_gs_60fps")


def test_long_exposure_end_to_end_with_stale(tmp_path):
    src = make_test_clip(tmp_path / "clip.mkv", 24, seconds=0.5)
    pipe = Pipeline(cfg_for(tmp_path, stale_every=5, persistence_s=0.01))
    seen = []
    orig = pipe.camera.capture

    def cap():
        c = orig()
        if c is not None:
            seen.append(c.meta["exposure_s"])
        return c
    pipe.camera.capture = cap
    try:
        res = pipe.process(src)
    finally:
        pipe.close()
    assert seen and all(e == pytest.approx(4 / 59.94) for e in seen)
    assert res.stats.verify_failures > 0 and res.stats.retries > 0
    check_output(src, res.output, 24, 12)
    s = decode(src, "0:v:0", "rgb24", 320, 240)
    o = decode(res.output, "0:v:0", "rgb48le", 320, 240)
    assert psnr(s, o) > 18
