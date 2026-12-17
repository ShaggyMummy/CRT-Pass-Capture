import numpy as np
import pytest

from crtpass.passes import frame_steps, plan_passes, plan_total_steps
from crtpass.strategy import HoldSettleStrategy, StrategyError, StrategyStats


def test_plan_default_and_case():
    assert plan_passes(["r", "G", "b"]) == ["R", "G", "B"]


def test_plan_rejects_bad_sequences():
    with pytest.raises(ValueError):
        plan_passes([])
    with pytest.raises(ValueError):
        plan_passes(["R", "R"])
    with pytest.raises(ValueError):
        plan_passes(["X"])


def test_frame_steps_split_channels():
    rgb = np.zeros((4, 6, 3), np.float32)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 0.1, 0.5, 0.9
    steps = frame_steps(7, rgb, ["R", "G", "B"])
    assert [s.pass_name for s in steps] == ["R", "G", "B"]
    assert all(s.frame_index == 7 for s in steps)
    assert np.allclose(steps[0].image, 0.1) and np.allclose(steps[2].image, 0.9)
    assert plan_total_steps(10, ["R", "G", "B"]) == 30


def test_planned_passes_not_implemented():
    rgb = np.zeros((2, 2, 3), np.float32)
    for p in ("C", "LUMA", "ALPHA"):
        assert plan_passes([p]) == [p]  # known name
        with pytest.raises(NotImplementedError):
            frame_steps(0, rgb, [p])


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeDisplay:
    def __init__(self):
        self.shown = []

    def show(self, f):
        self.shown.append(f)


class FakeCamera:
    """Yields labels; None entries simulate dropped frames."""

    def __init__(self, seq, clock):
        self.seq = list(seq)
        self.clock = clock

    def capture(self):
        from crtpass.strategy import Capture
        self.clock.t += 1 / 60
        v = self.seq.pop(0)
        if v is None:
            return None
        return Capture(np.full((2, 2), v, np.float32), meta={"exposure_start_s": self.clock.t})


def test_strategy_discards_and_retries():
    clk = FakeClock()
    disp = FakeDisplay()
    # discarded(0) kept(1=bad) ; retry: discarded(0) kept(None dropped) kept(2=good)
    cam = FakeCamera([0, 1, 0, None, 2], clk)
    stats = StrategyStats()
    st = HoldSettleStrategy(disp, cam, clk, discard_after_change=1, settle_refreshes=1, stats=stats)
    img = st.acquire(np.zeros((2, 2)), lambda c: (c[0, 0] == 2, "bad"), "t")
    assert img[0, 0] == 2
    assert stats.verify_failures == 1 and stats.retries == 1
    assert len(disp.shown) == 2  # shown once, re-shown once


def test_strategy_gives_up():
    clk = FakeClock()
    cam = FakeCamera([0] * 20, clk)
    st = HoldSettleStrategy(FakeDisplay(), cam, clk, max_retries=2)
    with pytest.raises(StrategyError):
        st.acquire(np.zeros((2, 2)), lambda c: (False, "never"), "t")
    assert st.stats.failed_steps == 1
