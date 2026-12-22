"""Hardware / simulator session shared by the four touchscreen modes.

Owns the CRT display backend, the CSI camera, a downscaled working buffer and
the calibration / batch-run helpers. Preview frames are resized immediately so
the Pi 3B+ never keeps a 1640×1232 stack in RAM.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

from ..calibrate import (Calibration, CalibrationError, evaluate_calibration,
                         geometry_from_charuco)
from ..camera import make_camera
from ..clock import RealClock, VirtualClock
from ..config import load_config
from ..display import make_display
from ..display.crt_window import CrtWindowDisplay, MemoryDisplay
from ..display.routing import choose_display_mode, resolve_layout
from ..geometry import homography_from_fiducials, rectify
from ..layout import Layout
from ..marker import MARKER_CELLS
from ..patterns import render_pattern
from ..pipeline import Pipeline
from ..camera.settings import (CameraSettings, load_camera_settings, save_camera_settings)
from ..clips import ClipPlayer
from ..demo_bars import render_colorbars, write_demo_clip
from ..manual_calib import ManualCalib, load_manual_calib, save_manual_calib
from ..mono import to_mono
from ..overscan import (COARSE_ROT_DEG, FINE_ROT_DEG, Overscan,
                        load_overscan, save_overscan)
from ..precompensate import PrecompensateDisplay
from ..scopes import downscale, field_exposure_seconds
from ..tone import calibrate_tone

log = logging.getLogger(__name__)


class _MirrorDisplay:
    """Pipeline display that also presents each frame on the labwc CRT window."""

    def __init__(self, inner, host):
        self.inner = inner
        self.host = host
        self.width = inner.width
        self.height = inner.height

    def show(self, frame):
        self.inner.show(frame)
        # Workers must not touch SDL. DualWindowHost queues the frame and the
        # UI thread presents it.
        self.host.present_crt(frame)

    def close(self):
        self.inner.close()

    def __getattr__(self, name):
        return getattr(self.inner, name)


class JobControl:
    """Pause / stop flag plus once-per-pass callback for the run monitor."""

    def __init__(self, session: "UiSession"):
        self.session = session
        self.stopped = False
        self._pause = threading.Event()
        self._pause.set()

    def pause(self) -> None:
        self._pause.clear()
        self.session.monitor.pause(time.monotonic())

    def resume(self) -> None:
        self.session.monitor.resume(time.monotonic())
        self._pause.set()

    def stop(self) -> None:
        self.stopped = True
        self._pause.set()
        self.session.monitor.stop(time.monotonic())

    def wait_if_paused(self) -> None:
        self._pause.wait()

    def on_pass(self, frame_index, pass_index, pass_name, source, capture, screen) -> None:
        self.session.monitor.note_pass(time.monotonic(), frame_index, pass_index, pass_name,
                                       source=source, capture=capture)
        # once-per-pass preview: keep the latest downscaled pair only
        ui = self.session.cfg["ui"]
        self.session.last_source = downscale(source, int(ui["preview_width"]), int(ui["preview_height"]))
        self.session.last_capture = downscale(capture, int(ui["preview_width"]), int(ui["preview_height"]))
        self.session.last_screen = screen


class UiSession:
    def __init__(self, cfg: dict, *, sim: bool = False, display_mode: str = "auto",
                 headless: bool = False, input_path: str | None = None, crt_host=None):
        self.cfg = cfg
        self.sim = bool(sim or cfg["backend"]["display"] == "simulator"
                        or cfg["backend"]["camera"] == "simulator")
        if sim:
            cfg["backend"]["display"] = "simulator"
            cfg["backend"]["camera"] = "simulator"
        self.display_mode = choose_display_mode(display_mode, self.sim, headless)
        self.headless = self.display_mode == "headless"
        self.layout_info = resolve_layout(cfg)
        d = cfg["display"]
        self.layout = Layout(int(d["width"]), int(d["height"]), marker_bits=MARKER_CELLS)
        # Interactive UI uses a real clock so preview pacing matches the panel.
        # The offline pipeline still uses VirtualClock when constructed on its own.
        self.clock = RealClock() if not self.sim else VirtualClock()
        self.crt_host = crt_host
        self.overscan = load_overscan(cfg)
        self.align_border = True
        self.display = PrecompensateDisplay(self._open_display(), self._precomp_state)
        cam_cfg = dict(cfg["camera"])
        if cfg["backend"]["camera"] == "simulator":
            cam_cfg.update(cfg["simulator"])
        cam_cfg.setdefault("preview_lores", tuple(cfg.get("ui", {}).get("preview_lores", (640, 480))))
        self.camera_settings = load_camera_settings(cfg)
        cam_cfg["mono"] = self.camera_settings.mono
        if cfg["backend"]["camera"] != "simulator":
            cam_cfg["width"] = self.camera_settings.width
            cam_cfg["height"] = self.camera_settings.height
        self.camera = make_camera(cfg["backend"]["camera"], cam_cfg, self.clock, self.display)
        self.manual_calib = load_manual_calib(cfg)
        self.rot_fine = True
        self.clips = ClipPlayer()
        self.demo_t = 0.0
        self.preview_exact = False
        self._calib_thread: threading.Thread | None = None
        self._calib_cancel = threading.Event()
        self._preview_lock = threading.Lock()
        self._preview_stop = threading.Event()
        self._preview_thread: threading.Thread | None = None
        self._pattern_preview = None
        self._pattern_preview_key = None
        self.preview_w = int(cfg["ui"]["preview_width"])
        self.preview_h = int(cfg["ui"]["preview_height"])
        self.pattern_name = "grid"
        self.pattern = render_pattern(self.pattern_name, self.layout.width, self.layout.height,
                                      self.layout)
        self.last_full = np.zeros((int(cam_cfg.get("height", 720)), int(cam_cfg.get("width", 960))),
                                  np.float32)
        self.last_preview = downscale(self.last_full, self.preview_w, self.preview_h)
        self.last_source = None
        self.last_capture = None
        self.last_screen = None
        self.calib: Calibration | None = None
        self.calib_metrics: dict = {}
        self.tone_info: dict = {}
        self.exposure_fields = int(cfg["timing"].get("exposure_fields", 4))
        self.analogue_gain = float(cfg["camera"].get("analogue_gain", 1.0))
        self.lift = 0.0
        self.gamma = 1.0
        self.gain = 1.0
        self.black_level = 0.0
        self.white_level = 1.0
        self.contrast = 1.0
        self._load_tone_sidecar()
        self.input_path = input_path
        self.apply_camera_settings(self.camera_settings)
        from ..monitor import RunMonitor
        self.monitor = RunMonitor()
        self.control: JobControl | None = None
        self._run_thread: threading.Thread | None = None
        self._run_error: str | None = None
        self.last_output: str | None = None
        self._run_lock = threading.Lock()
        self._camera_error: str | None = None
        self.align_pattern = self.pattern_name
        self.pattern_raw = self.pattern
        self._restore_after_run = False
        self.show_pattern(self.pattern_name)
        self.start_preview_pump()

    def _precomp_state(self) -> dict:
        return {
            "overscan": self.overscan,
            "manual": self.manual_calib,
            "black": self.black_level,
            "white": self.white_level,
            "contrast": self.contrast,
            "lift": self.lift,
            "gamma": self.gamma,
            "gain": self.gain,
            # Border stays off the overlay. ALIGN may draw it on the CRT only
            # when overscan is being dialled; keep the camera view comparable
            # to the unmodified overlay, so the border is not baked in.
            "border": False,
        }

    def _open_display(self):
        d = self.cfg["display"]
        w, h = int(d["width"]), int(d["height"])
        if self.display_mode == "labwc" and self.crt_host is not None:
            size = self.layout_info["crt_size"]
            if size[0] and size[1]:
                w, h = int(size[0]), int(size[1])
                self.cfg["display"]["width"] = w
                self.cfg["display"]["height"] = h
                self.layout = Layout(w, h, marker_bits=MARKER_CELLS)
            inner = (make_display("simulator", {**d, "width": w, "height": h}, self.clock)
                     if self.sim else MemoryDisplay(w, h, self.clock))
            return _MirrorDisplay(inner, self.crt_host)
        if self.sim or self.headless:
            if self.sim:
                return make_display("simulator", d, self.clock)
            return MemoryDisplay(w, h, self.clock)
        if self.display_mode == "labwc":
            size = self.layout_info["crt_size"]
            # keep pipeline layout in sync with the live composite mode
            if size[0] and size[1]:
                w, h = int(size[0]), int(size[1])
                self.cfg["display"]["width"] = w
                self.cfg["display"]["height"] = h
                self.layout = Layout(w, h, marker_bits=MARKER_CELLS)
            return CrtWindowDisplay(w, h, position=self.layout_info["crt_pos"], fullscreen=True)
        return make_display(self.cfg["backend"]["display"], d, self.clock)

    # ---- CRT + camera --------------------------------------------------
    def show_pattern(self, name: str) -> np.ndarray:
        self.pattern_name = name
        self.align_pattern = name
        raw = render_pattern(name, self.layout.width, self.layout.height, self.layout)
        self.pattern_raw = raw
        # Overlay is the unmodified ideal target. Pre-compensation happens in
        # the display wrapper on the way to Composite-1.
        self.pattern = raw
        self._pattern_preview = None
        self._pattern_preview_key = None
        self.display.show(raw)
        return self.pattern

    def refresh_crt(self) -> None:
        """Re-send the current ideal pattern through the live pre-compensation."""
        raw = getattr(self, "pattern_raw", None)
        if raw is None:
            self.show_pattern(self.pattern_name or "grid")
            return
        self.display.show(raw)

    def pump_crt(self) -> None:
        host = self.crt_host
        if host is not None and hasattr(host, "pump_crt"):
            host.pump_crt()

    def poll_run(self) -> None:
        """Present queued CRT frames and restore the live pattern after a run."""
        self.pump_crt()
        thread = self._run_thread
        if self._restore_after_run and (thread is None or not thread.is_alive()):
            self._restore_after_run = False
            try:
                self.show_pattern(self.pattern_name or "grid")
            except Exception:
                log.exception("failed to restore CRT pattern after run")

    def _decode_preview(self, image: np.ndarray) -> np.ndarray:
        method = getattr(self, "camera_settings", None)
        name = method.mono if method is not None else "LUMA"
        return to_mono(image, name)

    def grab_preview(self) -> np.ndarray:
        """Return the latest preview. Prefer the background pump when it is running."""
        if self._preview_thread is not None and self._preview_thread.is_alive():
            with self._preview_lock:
                preview = self.last_preview
            if preview is not None and float(np.max(preview)) > 1e-4:
                if self.preview_exact and self.last_full is not None:
                    return self.last_full
                return preview
        cap = self._grab_preview_frame()
        if cap is None or cap.image is None:
            return self.last_preview
        img = self._decode_preview(cap.image)
        with self._preview_lock:
            self.last_full = img
            self.last_preview = downscale(img, self.preview_w, self.preview_h)
        return self.last_full if self.preview_exact else self.last_preview

    def _grab_preview_frame(self):
        if self.preview_exact and hasattr(self.camera, "preview_main"):
            return self.camera.preview_main()
        if hasattr(self.camera, "preview"):
            return self.camera.preview()
        return self.camera.capture()

    def start_preview_pump(self) -> None:
        if self._preview_thread is not None and self._preview_thread.is_alive():
            return
        self._preview_stop.clear()

        def loop():
            while not self._preview_stop.is_set():
                if self.monitor.status == "running":
                    self._preview_stop.wait(0.05)
                    continue
                try:
                    cap = self._grab_preview_frame()
                    if cap is None or cap.image is None:
                        continue
                    img = self._decode_preview(cap.image)
                    small = downscale(img, self.preview_w, self.preview_h)
                    with self._preview_lock:
                        self.last_full = img
                        self.last_preview = small
                except Exception as e:
                    log.debug("preview pump: %s", e)
                    self._preview_stop.wait(0.05)

        self._preview_thread = threading.Thread(target=loop, name="crtpass-preview", daemon=True)
        self._preview_thread.start()

    def stop_preview_pump(self) -> None:
        self._preview_stop.set()
        if self._preview_thread is not None:
            self._preview_thread.join(timeout=1.5)
            self._preview_thread = None

    def pattern_preview(self) -> np.ndarray:
        """Cached CRT pattern resampled to the preview pane size."""
        key = (self.pattern_name, self.preview_w, self.preview_h, id(self.pattern))
        if self._pattern_preview is None or self._pattern_preview_key != key:
            self._pattern_preview = downscale(self.pattern, self.preview_w, self.preview_h)
            self._pattern_preview_key = key
        return self._pattern_preview

    def compensation_preview(self, preview: np.ndarray) -> np.ndarray:
        """Camera preview stays the unmodified optical view of the CRT."""
        return preview

    def grab_full(self) -> np.ndarray:
        # pause live preview so a full-res still capture can run
        pumping = self._preview_thread is not None and self._preview_thread.is_alive()
        if pumping:
            self.stop_preview_pump()
        if hasattr(self.camera, "enter_still"):
            self.camera.enter_still()
        # settle a couple of frames after a pattern change
        for _ in range(2):
            cap = self.camera.capture()
        cap = self.camera.capture()
        if cap is None:
            cap = self.camera.capture()
        if cap is None:
            raise CalibrationError("camera returned no frame")
        img = self._decode_preview(cap.image)
        self.last_full = img
        self.last_preview = downscale(img, self.preview_w, self.preview_h)
        if hasattr(self.camera, "enter_preview"):
            self.camera.enter_preview()
        if pumping:
            self.start_preview_pump()
        return img

    def apply_exposure_fields(self, fields: int) -> None:
        self.exposure_fields = int(fields)
        seconds = field_exposure_seconds(self.exposure_fields,
                                         float(self.cfg["timing"].get("field_hz", 59.94)))
        if hasattr(self.camera, "set_exposure_s"):
            self.camera.set_exposure_s(seconds)
        else:
            self.camera.exposure_override_s = seconds

    def apply_gain(self, gain: float) -> None:
        self.analogue_gain = float(gain)
        if hasattr(self.camera, "set_analogue_gain"):
            self.camera.set_analogue_gain(self.analogue_gain)

    def overscan_path(self) -> Path:
        return Path(self.cfg["paths"]["work"]) / "overscan.json"

    def nudge_overscan(self, edge: str, delta: int) -> Overscan:
        self.overscan = self.overscan.nudge(edge, delta, self.layout.width, self.layout.height)
        self.refresh_crt()
        return self.overscan

    def reset_overscan(self) -> Overscan:
        self.overscan = self.overscan.reset_unlocked()
        self.refresh_crt()
        return self.overscan

    def toggle_lock(self, name: str) -> Overscan:
        self.overscan = self.overscan.toggle_lock(name)
        return self.overscan

    def save_overscan(self) -> Path:
        path = save_overscan(self.overscan, self.overscan_path())
        self.cfg.setdefault("ui", {})["overscan"] = self.overscan.as_dict()
        return path

    def rotation_step(self) -> float:
        return FINE_ROT_DEG if self.rot_fine else COARSE_ROT_DEG

    def nudge_rotation(self, direction: int) -> Overscan:
        self.overscan = self.overscan.nudge_rotation(direction * self.rotation_step(),
                                                     self.layout.width, self.layout.height)
        self.refresh_crt()
        return self.overscan

    def reset_rotation(self) -> Overscan:
        self.overscan.rotation_deg = 0.0
        self.refresh_crt()
        return self.overscan

    def camera_path(self) -> Path:
        return Path(self.cfg["paths"]["work"]) / "camera.json"

    def apply_camera_settings(self, settings: CameraSettings | None = None) -> CameraSettings:
        previous = CameraSettings.from_dict(self.camera_settings.as_dict())
        if settings is not None:
            self.camera_settings = settings.clamp()
        s = self.camera_settings
        self.analogue_gain = float(s.analogue_gain)
        pumping = self._preview_thread is not None and self._preview_thread.is_alive()
        if pumping:
            self.stop_preview_pump()
        try:
            if hasattr(self.camera, "apply_ui_settings"):
                self.camera.apply_ui_settings(s)
            else:
                if hasattr(self.camera, "set_exposure_s") and not s.ae_auto:
                    self.camera.set_exposure_s(s.exposure_s)
                if hasattr(self.camera, "set_analogue_gain"):
                    self.camera.set_analogue_gain(s.analogue_gain)
                if hasattr(self.camera, "mono_method"):
                    self.camera.mono_method = s.mono
                if hasattr(self.camera, "contrast"):
                    self.camera.contrast = s.contrast
            self._camera_error = None
        except Exception as e:
            log.exception("camera settings rejected")
            self.camera_settings = previous
            self._camera_error = f"camera mode rejected: {e}"
            if hasattr(self.camera, "apply_ui_settings"):
                try:
                    self.camera.apply_ui_settings(previous)
                except Exception:
                    log.exception("camera revert failed")
        finally:
            if pumping:
                self.start_preview_pump()
        return self.camera_settings

    def save_camera_settings(self) -> Path:
        return save_camera_settings(self.camera_settings, self.camera_path())

    def reset_camera_settings(self) -> CameraSettings:
        self.camera_settings = CameraSettings()
        return self.apply_camera_settings()

    def manual_calib_path(self) -> Path:
        return Path(self.cfg["paths"]["work"]) / "manual_calib.json"

    def save_manual_calib(self) -> Path:
        return save_manual_calib(self.manual_calib, self.manual_calib_path())

    def tone_path(self) -> Path:
        return Path(self.cfg["paths"]["work"]) / "tone.json"

    def _load_tone_sidecar(self) -> None:
        path = Path(self.cfg["paths"]["work"]) / "tone.json"
        if not path.exists():
            return
        try:
            import json
            data = json.loads(path.read_text())
            self.lift = float(data.get("lift", self.lift))
            self.gamma = float(data.get("gamma", self.gamma))
            self.gain = float(data.get("gain", self.gain))
            self.black_level = float(data.get("black_level", self.black_level))
            self.white_level = float(data.get("white_level", self.white_level))
            self.contrast = float(data.get("contrast", self.contrast))
        except Exception:
            pass

    def save_tone(self) -> Path:
        import json
        path = self.tone_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "lift": self.lift, "gamma": self.gamma, "gain": self.gain,
            "black_level": self.black_level, "white_level": self.white_level,
            "contrast": self.contrast,
        }, indent=2) + "\n")
        return path

    def reset_tone(self) -> None:
        self.lift = 0.0
        self.gamma = 1.0
        self.gain = 1.0
        self.black_level = 0.0
        self.white_level = 1.0
        self.contrast = 1.0
        self.refresh_crt()

    def reset_tone_param(self, name: str) -> None:
        """Reset one TONE control to its default and refresh Composite-1."""
        defaults = {
            "black": ("black_level", 0.0),
            "white": ("white_level", 1.0),
            "gamma": ("gamma", 1.0),
            "contrast": ("contrast", 1.0),
            "lift": ("lift", 0.0),
            "gain": ("gain", 1.0),
        }
        if name in defaults:
            attr, value = defaults[name]
            setattr(self, attr, value)
        elif name == "exp":
            self.apply_exposure_fields(int(self.cfg["timing"].get("exposure_fields", 4)))
        elif name == "iso":
            self.apply_gain(1.0)
        else:
            raise ValueError(f"unknown tone parameter {name!r}")
        self.refresh_crt()

    def tone_preview(self, preview: np.ndarray) -> np.ndarray:
        x = np.asarray(preview, dtype=np.float32)
        span = max(1e-3, float(self.white_level) - float(self.black_level))
        x = np.clip((x - float(self.black_level)) / span, 0.0, 1.0)
        x = np.clip((x - 0.5) * float(self.contrast) + 0.5, 0.0, 1.0)
        from ..scopes import apply_lift_gamma_gain
        return apply_lift_gamma_gain(x, self.lift, self.gamma, self.gain)

    def ensure_demo_input(self) -> Path:
        work = Path(self.cfg["paths"]["work"])
        path = work / "demo_colorbars.mkv"
        if not path.exists():
            write_demo_clip(path, seconds=2.0, fps=24.0, width=640, height=480)
        return path

    def demo_frame(self) -> np.ndarray:
        rgb = render_colorbars(640, 480, t=self.demo_t, fps=24.0)
        self.demo_t += 1.0 / 24.0
        return rgb.astype(np.float32).mean(axis=2) / 255.0

    def outbox_dir(self) -> Path:
        return Path(self.cfg["paths"]["outbox"])

    # ---- calibration ---------------------------------------------------
    def restore_align_pattern(self) -> None:
        self.show_pattern(self.align_pattern or "grid")

    def start_autocal(self) -> None:
        if self._calib_thread is not None and self._calib_thread.is_alive():
            return
        self._calib_cancel.clear()
        self.calib_metrics = {"status": "running", "stage": "starting", "method": "closed-loop"}

        def worker():
            from ..autocal import run_closed_loop
            self.stop_preview_pump()
            try:
                run_closed_loop(self, frames=3, cancel=self._calib_cancel.is_set,
                                progress=lambda m: self.calib_metrics.update(m))
            finally:
                self.start_preview_pump()

        self._calib_thread = threading.Thread(target=worker, name="crtpass-autocal", daemon=True)
        self._calib_thread.start()

    def cancel_autocal(self) -> None:
        self._calib_cancel.set()

    def run_geometry_calibration(self) -> dict:
        """Closed-loop calibrate, blocking until finished. Used by tests and screenshots."""
        from ..autocal import run_closed_loop
        self.stop_preview_pump()
        try:
            return run_closed_loop(self, frames=2, cancel=lambda: False,
                                   progress=lambda m: self.calib_metrics.update(m))
        finally:
            self.start_preview_pump()

    def _legacy_geometry_calibration(self) -> dict:
        """Flash ChArUco, fiducials, white and black; save the model."""
        restore = self.align_pattern or self.pattern_name or "grid"
        self.calib_metrics = {"status": "running", "step": "charuco"}
        try:
            self.show_pattern("charuco")
            charuco_cap = self.grab_full()
            H, geo = geometry_from_charuco(charuco_cap, self.layout)
            self.calib_metrics.update(geo)
            self.calib_metrics["step"] = "fiducials"
            self.show_pattern("white")
            white_cap = self.grab_full()
            if H is None:
                H = homography_from_fiducials(white_cap, self.layout)
                geo["method"] = "fiducials"
            if H is None:
                self.calib_metrics.update({"status": "fail", "ok": False,
                                           "reasons": ["could not find fiducials or ChArUco corners"]})
                return self.calib_metrics
            self.calib_metrics["step"] = "black"
            self.show_pattern("black")
            black_cap = self.grab_full()
            white = rectify(white_cap, H, self.layout)
            black = rectify(black_cap, H, self.layout)
            k1 = float(geo.get("k1") or 0.0)
            gamma = float(self.cfg["calibration"].get("crt_gamma", 2.2))
            calib = Calibration(H, black, white, gamma, bool(self.cfg["calibration"].get("apply_gamma", True)),
                                dist_k1=k1, camera_size=(white_cap.shape[1], white_cap.shape[0]),
                                metrics=dict(geo))
            metrics = evaluate_calibration(calib, self.layout)
            metrics["status"] = "pass" if metrics["ok"] else "fail"
            metrics["step"] = "done"
            calib.metrics = metrics
            path = Path(self.cfg["paths"]["calibration"])
            calib.save(path)
            self.calib = calib
            self.calib_metrics = metrics
            self.grab_preview()
            log.info("geometry calibration %s -> %s", metrics["status"], path)
            return metrics
        except Exception as e:
            log.exception("geometry calibration failed")
            self.calib_metrics.update({"status": "fail", "ok": False, "reasons": [str(e)]})
            return self.calib_metrics
        finally:
            self.align_pattern = restore
            self.restore_align_pattern()

    def run_tone_calibration(self) -> dict:
        if self.calib is None:
            path = Path(self.cfg["paths"]["calibration"])
            if path.exists():
                self.calib = Calibration.load(path, bool(self.cfg["calibration"].get("apply_gamma", True)))
            else:
                self.run_geometry_calibration()
        if self.calib is None:
            return {"status": "fail", "reasons": ["geometry calibration missing"]}
        self.show_pattern("stepwedge")
        cap = self.grab_full()
        rect = self.calib.rectify_capture(cap, self.layout)
        tone = calibrate_tone(rect, self.layout)
        self.calib.tone_lut = tone.lut
        self.calib.crt_gamma = float(tone.gamma)
        path = Path(self.cfg["paths"]["calibration"])
        self.calib.save(path)
        info = {"status": "pass" if tone.rms < 0.15 else "fail",
                "gamma": tone.gamma, "rms": tone.rms,
                "measured": tone.measured.tolist(), "targets": tone.targets.tolist()}
        self.tone_info = info
        return info

    # ---- batch run -----------------------------------------------------
    @staticmethod
    def is_source_file(path: str | Path | None) -> bool:
        """True only for an explicit existing file. ``Path('')`` is ``.`` and must not count."""
        if path is None:
            return False
        text = str(path).strip()
        if text in ("", ".", "./"):
            return False
        try:
            return Path(text).is_file()
        except OSError:
            return False

    def resolve_run_source(self, src: str | Path | None = None) -> Path:
        candidate = src if src is not None else self.input_path
        if self.is_source_file(candidate):
            return Path(str(candidate))
        return self.ensure_demo_input()

    def start_run(self, src: str | Path | None = None) -> None:
        with self._run_lock:
            if self._run_thread and self._run_thread.is_alive():
                return
            try:
                path = self.resolve_run_source(src)
            except Exception as e:
                self._run_error = f"demo source failed: {e}"
                self.monitor.status = "fail"
                return
            if not self.is_source_file(path):
                self._run_error = f"input not found: {path}"
                self.monitor.status = "fail"
                return
            from ..source import probe
            info = probe(str(path))
            n_frames = info.n_frames or max(1, int(round(info.duration * float(info.fps))))
            self.monitor.start(time.monotonic(), n_frames, len(self.cfg["passes"]["sequence"]))
            self.control = JobControl(self)
            self._run_error = None
            self.last_output = None

            def worker():
                self.stop_preview_pump()
                pipe = Pipeline(self.cfg, display=self.display, camera=self.camera, clock=self.clock)
                try:
                    result = pipe.process(path, control=self.control, apply_auto_calib=True)
                    self.last_output = result.output
                    if self.control and not self.control.stopped:
                        self.monitor.finished = True
                        self.monitor.status = "done"
                        self.clips.refresh(self.outbox_dir())
                except Exception as e:
                    self._run_error = str(e)
                    if self.control and self.control.stopped:
                        self.monitor.status = "stopped"
                    else:
                        self.monitor.status = "fail"
                    log.exception("batch run failed")
                finally:
                    try:
                        pipe.close()
                    except Exception:
                        log.exception("pipeline close failed")
                    if hasattr(self.camera, "enter_preview"):
                        try:
                            self.camera.enter_preview()
                        except Exception:
                            pass
                    self._restore_after_run = True
                    self.start_preview_pump()

            self._run_thread = threading.Thread(target=worker, name="crtpass-run", daemon=True)
            self._run_thread.start()

    def pause_run(self) -> None:
        with self._run_lock:
            if self.control:
                if self.monitor.paused:
                    self.control.resume()
                else:
                    self.control.pause()

    def stop_run(self) -> None:
        with self._run_lock:
            control = self.control
            thread = self._run_thread
        if control:
            control.stop()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            # Keep presenting queued Composite-1 frames while the worker winds down.
            deadline = time.monotonic() + 1.5
            while thread.is_alive() and time.monotonic() < deadline:
                self.pump_crt()
                thread.join(timeout=0.02)
        self.poll_run()

    def close(self) -> None:
        self.stop_preview_pump()
        self.stop_run()
        self.cancel_autocal()
        if self._calib_thread is not None and self._calib_thread.is_alive():
            self._calib_thread.join(timeout=1.5)
        try:
            self.clips.close()
        except Exception:
            pass
        self._close_with_timeout(getattr(self.camera, "close", None), 1.5)
        self._close_with_timeout(getattr(self.display, "close", None), 1.5)

    @staticmethod
    def _close_with_timeout(fn, timeout: float) -> None:
        if fn is None:
            return
        done = threading.Event()

        def run():
            try:
                fn()
            except Exception:
                log.exception("close failed")
            finally:
                done.set()

        worker = threading.Thread(target=run, name="crtpass-close", daemon=True)
        worker.start()
        if not done.wait(timeout):
            log.warning("close timed out after %.1fs", timeout)
