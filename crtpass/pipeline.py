"""End-to-end processing of one source file."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from .calibrate import Calibration, calibrate, identity_calibration
from .camera import make_camera
from .clock import RealClock, VirtualClock
from .display import make_display
from .layout import Layout
from .marker import MARKER_CELLS, encode
from .passes import frame_steps, plan_passes
from .source import SourceInfo, iter_frames, probe
from .stitch import combine_rgb, extract_content
from .strategy import StrategyStats, make_strategy
from .verify import Verifier
from .writers.exr import ExrSequenceWriter
from .writers.mkv import MkvWriter

log = logging.getLogger(__name__)


def _apply_tone_sidecar(image, cfg):
    """Apply saved TONE tab black/white/gamma/contrast when the sidecar exists."""
    import json
    from pathlib import Path
    import numpy as np
    path = Path((cfg.get("paths") or {}).get("work", "work")) / "tone.json"
    if not path.exists():
        return image
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return image
    x = np.asarray(image, dtype=np.float32)
    black = float(data.get("black_level", 0.0))
    white = float(data.get("white_level", 1.0))
    span = max(1e-3, white - black)
    x = np.clip((x - black) / span, 0.0, 1.0)
    contrast = float(data.get("contrast", 1.0))
    x = np.clip((x - 0.5) * contrast + 0.5, 0.0, 1.0)
    gamma = float(data.get("gamma", 1.0) or 1.0)
    if gamma != 1.0:
        x = np.power(x, gamma)
    gain = float(data.get("gain", 1.0))
    lift = float(data.get("lift", 0.0))
    return np.clip((x + lift) * gain, 0.0, 1.0).astype(np.float32)


@dataclass
class JobResult:
    source: str
    output: str
    info: SourceInfo
    frames: int
    stats: StrategyStats
    seconds: float
    exr_dir: str | None = None
    calibrated: bool = False
    extra: dict = field(default_factory=dict)


class Pipeline:
    """Holds the display, camera and calibration across jobs."""

    def __init__(self, cfg: dict, display=None, camera=None, clock=None):
        self.cfg = cfg
        d = cfg["display"]
        self.layout = Layout(int(d["width"]), int(d["height"]), marker_bits=MARKER_CELLS)
        sim = cfg["backend"]["display"] == "simulator" or cfg["backend"]["camera"] == "simulator"
        self.clock = clock if clock is not None else (VirtualClock() if sim else RealClock())
        self.display = display if display is not None else make_display(cfg["backend"]["display"], d, self.clock)
        cam_cfg = dict(cfg["camera"])
        if cfg["backend"]["camera"] == "simulator":
            cam_cfg.update(cfg["simulator"])
        self.camera = camera if camera is not None else make_camera(
            cfg["backend"]["camera"], cam_cfg, self.clock, self.display)
        self._owns_hw = display is None and camera is None
        t = cfg["timing"]
        self.stats = StrategyStats()
        trig = None
        if t.get("use_hardware_trigger"):
            from .strategy import GpioTrigger
            trig = GpioTrigger(pin=int(t.get("trigger_pin", 17)))
        strat_kwargs = dict(
            max_retries=int(t["max_retries"]), use_trigger=bool(t.get("use_hardware_trigger")),
            stats=self.stats)
        if t["strategy"] == "frame_stepped":
            strat_kwargs.update(field_hz=float(t.get("field_hz", d["refresh_hz"])),
                                exposure_fields=int(t["exposure_fields"]),
                                settle_fields=int(t["settle_fields"]),
                                discard_after_change=int(t["discard_after_change"]))
        else:
            strat_kwargs.update(refresh_hz=float(d["refresh_hz"]),
                                hold_refreshes=int(t["hold_refreshes"]),
                                settle_refreshes=int(t["settle_refreshes"]),
                                discard_after_change=int(t["discard_after_change"]))
        self.strategy = make_strategy(t["strategy"], self.display, self.camera, self.clock, trig,
                                      **strat_kwargs)
        self.sequence = plan_passes(cfg["passes"]["sequence"])
        self.calib: Calibration | None = None

    # ---- calibration ---------------------------------------------------
    def ensure_calibration(self, force: bool = False) -> Calibration:
        c = self.cfg["calibration"]
        path = Path(self.cfg["paths"]["calibration"])
        if not c["enabled"]:
            self.calib = identity_calibration(self.layout)
        elif not force and self.calib is not None:
            pass
        elif not force and c.get("reuse") and path.exists():
            self.calib = Calibration.load(path, bool(c["apply_gamma"]))
            log.info("loaded calibration %s", path)
        else:
            self.calib = calibrate(self.strategy, self.layout, float(c["crt_gamma"]),
                                   bool(c["apply_gamma"]), int(c.get("average", 2)))
            self.calib.save(path)
        return self.calib

    # ---- one job ---------------------------------------------------------
    def process(self, src: str | Path, out: str | Path | None = None,
                control=None, apply_auto_calib: bool = True) -> JobResult:
        """Process one source file.

        ``control`` is an optional object with ``wait_if_paused()``, ``stopped``
        and ``on_pass(frame_index, pass_index, pass_name, source, capture, screen)``
        used by the touchscreen run monitor. Existing callers omit it.
        """
        t0 = time.monotonic()
        src = Path(src)
        info = probe(str(src))
        o = self.cfg["output"]
        out = Path(out) if out else Path(self.cfg["paths"]["outbox"]) / f"{src.stem}{o['suffix']}.mkv"
        if apply_auto_calib:
            calib = self.ensure_calibration()
        else:
            calib = identity_calibration(self.layout)
            self.calib = calib
        verifier = Verifier(self.layout, calib.homography, bool(self.cfg["verify"]["enabled"]),
                            camera_size=getattr(calib, "camera_size", None))
        work = Path(self.cfg["paths"]["work"])
        work.mkdir(parents=True, exist_ok=True)

        composite_ok = all(p in self.sequence for p in "RGB")
        writer = MkvWriter(out, info.width, info.height, info.fps, self.sequence, str(src),
                           bool(o["copy_audio"]) and info.has_audio, o["pass_pix_fmt"], work,
                           composite=composite_ok)
        exr = None
        exr_dir = None
        if o.get("exr"):
            exr_dir = out.with_suffix("").parent / f"{out.stem}_exr"
            exr = ExrSequenceWriter(exr_dir, info.width, info.height, self.sequence, composite_ok)

        n = 0
        try:
            for idx, rgb in enumerate(iter_frames(str(src), info.width, info.height)):
                passes = {}
                for p_i, step in enumerate(frame_steps(idx, rgb, self.sequence)):
                    if control is not None:
                        control.wait_if_paused()
                        if getattr(control, "stopped", False):
                            raise RuntimeError("capture stopped from the touchscreen")
                    screen = self.layout.compose(step.image, encode(step.pass_name, idx),
                                                 (info.width, info.height))
                    label = f"frame {idx} pass {step.pass_name}"

                    def check(cap, p=step.pass_name, i=idx, shown=screen):
                        r = verifier.check(cap, p, i, expected=shown)
                        return r.ok, r.reason

                    cap = self.strategy.acquire(screen, check, label)
                    if calib.homography is not None:
                        warped, mask = calib.rectify_capture_masked(cap, self.layout)
                        rect = calib.correct(warped, mask=mask)
                    else:
                        rect = calib.correct(verifier.rectify(cap))
                    # UI sessions pre-compensate curve, corners and tone on the
                    # frame sent to Composite-1. Applying those again here would
                    # double-correct the capture. CLI runs still post-correct.
                    if not getattr(self.display, "precompensates", False):
                        from .manual_calib import apply_manual_calib, load_manual_calib
                        manual = load_manual_calib(self.cfg)
                        if manual.active():
                            rect = apply_manual_calib(rect, manual)
                        rect = _apply_tone_sidecar(rect, self.cfg)
                    passes[step.pass_name] = extract_content(rect, self.layout, info.width, info.height)
                    if control is not None:
                        control.on_pass(idx, p_i, step.pass_name, step.image, cap, screen)
                comp = combine_rgb(passes) if composite_ok else None
                writer.write_frame(passes, comp)
                if exr:
                    exr.write_frame(passes, comp)
                n += 1
                if n % 24 == 0:
                    log.info("%s: %d frames", src.name, n)
            writer.close()
            if exr:
                exr.close()
        except BaseException:
            writer.abort()
            raise
        return JobResult(str(src), str(out), info, n, self.stats, time.monotonic() - t0,
                         str(exr_dir) if exr_dir else None, self.cfg["calibration"]["enabled"])

    def close(self) -> None:
        if getattr(self, "_owns_hw", True):
            self.camera.close()
            self.display.close()
