"""800×480 four-mode touchscreen application.

Modes:
  ALIGN  live overlay of the camera feed on the projected CRT pattern
  CALIB  one-tap geometry / flat-field calibration with pass-fail metrics
  TONE   grayscale wedge, live histogram + waveform, exposure / gain / LGG
  RUN    batch capture monitor with pause / stop and ETA
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pygame

from ..aspect import letterbox_rgb
from ..overlay import blend_overlay, focus_loupe, preview_overlay, side_by_side
from ..scopes import (apply_lift_gamma_gain, clipping_stats, laplacian_sharpness,
                      luma_histogram, render_histogram_rgb, render_waveform_rgb, scope_roi,
                      waveform)
from . import theme as T
from .session import UiSession
from .widgets import Button, Slider, WidgetGroup

log = logging.getLogger(__name__)


def _font(size: int) -> pygame.font.Font:
    return pygame.font.Font(None, size)


def _blit_rgb(surf: pygame.Surface, rgb: np.ndarray, dest: pygame.Rect) -> None:
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    img = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    if img.get_size() != (dest.w, dest.h):
        img = pygame.transform.smoothscale(img, (dest.w, dest.h))
    surf.blit(img, dest)


def _blit_crt(surf: pygame.Surface, rgb: np.ndarray, dest: pygame.Rect) -> None:
    """Blit a CRT/camera preview into ``dest`` with 4:3 letterbox/pillarbox."""
    boxed = letterbox_rgb(rgb, dest.w, dest.h, fill=T.BG)
    _blit_rgb(surf, boxed, dest)


class TouchApp:
    def __init__(self, session: UiSession):
        self.session = session
        self.mode = "ALIGN"
        self.opacity = 0.40
        self.invert_diff = False
        self.loupe = False
        self.running = True
        self.surface = pygame.Surface((T.UI_W, T.UI_H))
        self._drag_slider = None
        self._status = "ready"
        self._ensure_widgets()

    def _ensure_widgets(self) -> None:
        self.tabs = [
            Button(pygame.Rect(i * T.TAB_W, 0, T.TAB_W, T.TAB_H), name, f"tab:{name}",
                   active=(name == self.mode))
            for i, name in enumerate(T.TABS)
        ]
        # ALIGN
        self.align = WidgetGroup()
        auto_on = bool(self.session.auto_comp)
        self.align.buttons.append(Button(
            pygame.Rect(528, 56, 256, 44),
            "AUTO COMP: ON" if auto_on else "AUTO COMP: OFF",
            "toggle:autocomp", active=auto_on))
        names = [("GRID", "pat:grid"), ("STAR", "pat:siemens"), ("BARS", "pat:focusbars"),
                 ("CORNER", "pat:corners"), ("CHARUCO", "pat:charuco")]
        for i, (lab, act) in enumerate(names):
            self.align.buttons.append(Button(pygame.Rect(528, 104 + i * 42, 256, 38), lab, act,
                                             active=self.session.pattern_name == act.split(":")[1]))
        self.align.buttons += [
            Button(pygame.Rect(528, 320, 124, 46), "DIFF", "toggle:diff", active=self.invert_diff),
            Button(pygame.Rect(660, 320, 124, 46), "LOUPE", "toggle:loupe", active=self.loupe),
        ]
        self.align.sliders.append(Slider(pygame.Rect(528, 372, 256, 48), "OVERLAY", "opacity",
                                         self.opacity, 0.0, 1.0))
        labels = [("L-", "ov:left:-2"), ("L+", "ov:left:2"),
                  ("R-", "ov:right:-2"), ("R+", "ov:right:2"),
                  ("T-", "ov:top:-2"), ("T+", "ov:top:2"),
                  ("B-", "ov:bottom:-2"), ("B+", "ov:bottom:2")]
        for i, (lab, act) in enumerate(labels):
            self.align.buttons.append(Button(pygame.Rect(12 + i * 48, 400, 44, 40), lab, act))
        self.align.buttons += [
            Button(pygame.Rect(400, 400, 56, 40), "RST", "ov:reset"),
            Button(pygame.Rect(460, 400, 56, 40), "SAVE", "ov:save"),
        ]
        # CALIB
        auto_on = bool(self.session.auto_comp)
        self.calib = WidgetGroup(buttons=[
            Button(pygame.Rect(516, 248, 268, 48),
                   "AUTO COMP: ON" if auto_on else "AUTO COMP: OFF",
                   "toggle:autocomp", active=auto_on),
            Button(pygame.Rect(24, 360, 360, 56), "RUN GEOMETRY CAL", "calib:geom"),
            Button(pygame.Rect(400, 360, 376, 56), "RELOAD FILE", "calib:reload"),
        ])
        # TONE
        self.tone = WidgetGroup()
        for i, fields in enumerate((1, 2, 4, 6)):
            self.tone.buttons.append(Button(
                pygame.Rect(528, 56 + i * 50, 256, 44),
                f"{fields} FIELD  {fields}/59.94s", f"exp:{fields}",
                active=self.session.exposure_fields == fields))
        self.tone.buttons.append(Button(pygame.Rect(528, 360, 256, 48), "RUN TONE CAL", "calib:tone"))
        self.tone.sliders += [
            Slider(pygame.Rect(12, 318, 250, 42), "GAIN", "again", self.session.analogue_gain, 1.0, 8.0, 0.1),
            Slider(pygame.Rect(270, 318, 242, 42), "LIFT", "lift", self.session.lift, -0.2, 0.2),
            Slider(pygame.Rect(12, 364, 250, 42), "GAMMA", "gamma", self.session.gamma, 0.6, 2.4),
            Slider(pygame.Rect(270, 364, 242, 42), "LUMA GAIN", "lgain", self.session.gain, 0.5, 1.8),
        ]
        # RUN
        self.run = WidgetGroup(buttons=[
            Button(pygame.Rect(16, 360, 180, 56), "START", "run:start"),
            Button(pygame.Rect(208, 360, 180, 56), "PAUSE", "run:pause"),
            Button(pygame.Rect(400, 360, 180, 56), "STOP", "run:stop", danger=True),
            Button(pygame.Rect(592, 360, 192, 56), "ALIGN", "tab:ALIGN"),
        ])

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._on_press(event.pos)
        elif event.type == pygame.MOUSEBUTTONUP:
            self._drag_slider = None
        elif event.type == pygame.MOUSEMOTION and self._drag_slider:
            self._on_drag(event.pos)
        elif event.type == pygame.FINGERDOWN:
            self._on_press((int(event.x * T.UI_W), int(event.y * T.UI_H)))

    def _on_press(self, pos) -> None:
        for tab in self.tabs:
            if tab.hit(pos):
                self.set_mode(tab.label)
                return
        group = {"ALIGN": self.align, "CALIB": self.calib, "TONE": self.tone, "RUN": self.run}[self.mode]
        dragged = group.drag(pos)
        if dragged:
            self._drag_slider = dragged[0]
            self._apply_slider(dragged[0], dragged[1])
            return
        action = group.click(pos)
        if action:
            self._do(action)

    def _on_drag(self, pos) -> None:
        group = {"ALIGN": self.align, "CALIB": self.calib, "TONE": self.tone, "RUN": self.run}[self.mode]
        dragged = group.drag(pos)
        if dragged:
            self._apply_slider(dragged[0], dragged[1])

    def _apply_slider(self, action: str, value: float) -> None:
        s = self.session
        if action == "opacity":
            self.opacity = value
        elif action == "again":
            s.apply_gain(value)
        elif action == "lift":
            s.lift = value
        elif action == "gamma":
            s.gamma = value
        elif action == "lgain":
            s.gain = value

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.session.align_border = mode == "ALIGN"
        if mode == "ALIGN":
            self.session.show_pattern(self.session.pattern_name or "grid")
        elif mode == "TONE":
            self.session.show_pattern("stepwedge")
        elif mode == "CALIB":
            self.session.show_pattern("charuco")
        self._ensure_widgets()

    def _do(self, action: str) -> None:
        s = self.session
        if action.startswith("tab:"):
            self.set_mode(action.split(":", 1)[1])
        elif action.startswith("pat:"):
            s.show_pattern(action.split(":", 1)[1])
            self._ensure_widgets()
        elif action == "toggle:diff":
            self.invert_diff = not self.invert_diff
            self._ensure_widgets()
        elif action == "toggle:loupe":
            self.loupe = not self.loupe
            self._ensure_widgets()
        elif action == "toggle:autocomp":
            s.set_auto_comp(not s.auto_comp)
            self._status = "AUTO COMP ON" if s.auto_comp else "AUTO COMP OFF — raw preview"
            self._ensure_widgets()
        elif action == "calib:geom":
            self._status = "calibrating geometry…"
            metrics = s.run_geometry_calibration()
            self._status = f"geometry {metrics.get('status', '?')}"
        elif action == "calib:tone":
            self._status = "calibrating tone…"
            info = s.run_tone_calibration()
            self._status = f"tone {info.get('status', '?')}  γ={info.get('gamma', 0):.2f}"
        elif action == "calib:reload":
            path = Path(s.cfg["paths"]["calibration"])
            if path.exists():
                from ..calibrate import Calibration
                s.calib = Calibration.load(path)
                self._status = f"loaded {path.name}"
            else:
                self._status = "no calibration file"
        elif action.startswith("exp:"):
            s.apply_exposure_fields(int(action.split(":")[1]))
            self._ensure_widgets()
        elif action == "run:start":
            s.start_run()
            self._status = "batch run started"
        elif action == "run:pause":
            s.pause_run()
        elif action == "run:stop":
            s.stop_run()
        elif action.startswith("ov:"):
            parts = action.split(":")
            if parts[1] == "reset":
                s.reset_overscan()
                self._status = "overscan reset"
            elif parts[1] == "save":
                path = s.save_overscan()
                self._status = f"overscan saved {path.name}"
            else:
                s.nudge_overscan(parts[1], int(parts[2]))
                ov = s.overscan
                self._status = f"overscan L{ov.left} R{ov.right} T{ov.top} B{ov.bottom}"
            self._ensure_widgets()

    def tick_preview(self) -> None:
        """Refresh the downscaled camera buffer. Skipped during a live batch run."""
        if self.mode == "RUN" and self.session.monitor.status == "running":
            return
        try:
            self.session.grab_preview()
        except Exception as e:
            self._status = f"camera: {e}"

    def draw(self) -> pygame.Surface:
        surf = self.surface
        surf.fill(T.BG)
        for tab in self.tabs:
            tab.active = tab.label == self.mode
            tab.draw(surf)
        if self.mode == "ALIGN":
            self._draw_align(surf)
        elif self.mode == "CALIB":
            self._draw_calib(surf)
        elif self.mode == "TONE":
            self._draw_tone(surf)
        else:
            self._draw_run(surf)
        self._draw_status(surf)
        return surf

    def _draw_align(self, surf: pygame.Surface) -> None:
        s = self.session
        preview = s.last_preview if s.last_preview is not None else s.last_full
        preview = s.compensation_preview(preview)
        overlay = preview_overlay(preview, s.pattern_preview(), s.preview_w, s.preview_h,
                                  opacity=self.opacity, invert_diff=self.invert_diff)
        dest = pygame.Rect(12, 56, 504, 268)
        _blit_crt(surf, overlay, dest)
        pygame.draw.rect(surf, T.LINE, dest, 1)
        sharp = laplacian_sharpness(preview)
        meter = pygame.Rect(12, 328, 250, 24)
        pygame.draw.rect(surf, T.PANEL, meter, border_radius=4)
        fill_w = int(min(1.0, sharp / 0.05) * (meter.w - 4))
        pygame.draw.rect(surf, T.ACCENT, (meter.x + 2, meter.y + 2, fill_w, meter.h - 4), border_radius=3)
        label = _font(20).render(f"FOCUS  {sharp:.4f}", True, T.TEXT)
        surf.blit(label, (meter.x + 8, meter.y + 5))
        if self.loupe:
            loupe = focus_loupe(preview, crop=40, scale=3)
            _blit_rgb(surf, loupe, pygame.Rect(380, 324, 132, 72))
        ov = s.overscan
        surf.blit(_font(18).render(
            f"OVERSCAN  L{ov.left} R{ov.right} T{ov.top} B{ov.bottom}",
            True, T.MUTED), (12, 356))
        self.align.draw(surf)

    def _draw_calib(self, surf: pygame.Surface) -> None:
        s = self.session
        dest = pygame.Rect(16, 60, 480, 280)
        preview = s.compensation_preview(s.last_preview)
        overlay = preview_overlay(preview, s.pattern_preview(), s.preview_w, s.preview_h, opacity=0.35)
        _blit_crt(surf, overlay, dest)
        pygame.draw.rect(surf, T.LINE, dest, 1)
        m = s.calib_metrics or {}
        status = str(m.get("status", "idle")).upper()
        color = T.OK if status == "PASS" else (T.DANGER if status == "FAIL" else T.AMBER)
        surf.blit(_font(36).render(status, True, color), (516, 64))
        lines = [
            f"method  {m.get('method', '—')}",
            f"corners {m.get('corners', '—')}",
            f"RMSE    {m.get('rmse', float('nan')):.2f} px" if isinstance(m.get("rmse"), (int, float)) else "RMSE    —",
            f"flat    {m.get('uniformity', float('nan')):.2f}" if isinstance(m.get("uniformity"), (int, float)) else "flat    —",
            f"range   {m.get('contrast', float('nan')):.2f}" if isinstance(m.get("contrast"), (int, float)) else "range   —",
            f"k1      {m.get('k1', 0) or 0:.3f}",
        ]
        for i, line in enumerate(lines):
            surf.blit(_font(22).render(line, True, T.TEXT), (516, 112 + i * 28))
        reasons = m.get("reasons") or []
        if reasons:
            surf.blit(_font(18).render("; ".join(reasons)[:48], True, T.DANGER), (516, 228))
        self.calib.draw(surf)

    def _draw_tone(self, surf: pygame.Surface) -> None:
        s = self.session
        tweaked = apply_lift_gamma_gain(s.last_preview, s.lift, s.gamma, s.gain)
        dest = pygame.Rect(12, 56, 500, 148)
        rgb = np.repeat((np.clip(tweaked, 0, 1) * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        _blit_crt(surf, rgb, dest)
        pygame.draw.rect(surf, T.LINE, dest, 1)
        scoped = scope_roi(tweaked)
        clip = clipping_stats(scoped)
        hist = luma_histogram(scoped, bins=64)
        hist_rgb = render_histogram_rgb(hist, 500, 40, clip)
        wfm_rgb = render_waveform_rgb(waveform(scoped, width=250, height=40), 500, 40)
        _blit_rgb(surf, hist_rgb, pygame.Rect(12, 208, 500, 40))
        _blit_rgb(surf, wfm_rgb, pygame.Rect(12, 250, 500, 40))
        surf.blit(_font(16).render("HIST", True, T.MUTED), (16, 210))
        surf.blit(_font(16).render("WFM", True, T.MUTED), (16, 252))
        blk = "CLIP" if clip.black_clipped else "ok"
        wht = "CLIP" if clip.white_clipped else "ok"
        surf.blit(_font(18).render(
            f"0% {clip.black_pct*100:.1f}% {blk}     100% {clip.white_pct*100:.1f}% {wht}     "
            f"p01 {clip.p01:.2f}   p99 {clip.p99:.2f}",
            True, T.AMBER if (blk == "CLIP" or wht == "CLIP") else T.MUTED), (12, 294))
        self.tone.draw(surf)
        if s.tone_info:
            surf.blit(_font(18).render(
                f"LUT γ={s.tone_info.get('gamma', 0):.2f}  rms={s.tone_info.get('rms', 0):.3f}",
                True, T.ACCENT), (528, 416))

    def _draw_run(self, surf: pygame.Surface) -> None:
        import time
        s = self.session
        snap = s.monitor.snapshot(time.monotonic())
        left = s.last_source if s.last_source is not None else np.zeros((120, 160), np.float32)
        right = s.last_capture if s.last_capture is not None else s.last_preview
        surf.blit(_font(18).render("SOURCE", True, T.MUTED), (16, 52))
        surf.blit(_font(18).render("CAPTURE", True, T.MUTED), (408, 52))
        pair = side_by_side(left, right, 768, 210)
        _blit_rgb(surf, pair, pygame.Rect(16, 70, 768, 210))
        # progress bar
        bar = pygame.Rect(16, 288, 768, 22)
        pygame.draw.rect(surf, T.PANEL, bar, border_radius=4)
        pygame.draw.rect(surf, T.ACCENT, (bar.x, bar.y, int(bar.w * snap["progress"]), bar.h),
                         border_radius=4)
        info = (f"frame {snap['frame_index']+1}/{snap['total_frames']}   "
                f"pass {snap['pass_name'] or '—'}   "
                f"{snap['captures_done']}/{snap['total_passes']}   "
                f"elapsed {snap['elapsed_hms']}   ETA {snap['eta_hms']}   {snap['status']}")
        surf.blit(_font(22).render(info, True, T.TEXT), (16, 318))
        if s._run_error:
            surf.blit(_font(18).render(s._run_error[:70], True, T.DANGER), (16, 340))
        self.run.buttons[1].label = "RESUME" if s.monitor.paused else "PAUSE"
        self.run.draw(surf)

    def _draw_status(self, surf: pygame.Surface) -> None:
        y = T.UI_H - T.STATUS_H
        pygame.draw.rect(surf, T.PANEL, (0, y, T.UI_W, T.STATUS_H))
        mode = "SIM" if self.session.sim else "PI"
        extra = self._status
        if self.mode == "RUN":
            extra = self.session.monitor.status
        comp = "COMP ON" if self.session.auto_comp else "COMP OFF"
        text = (f"{mode}  {self.session.display_mode}  {self.session.layout.width}x"
                f"{self.session.layout.height}  {comp}  {extra}")
        surf.blit(_font(20).render(text, True, T.MUTED), (10, y + 7))

    def save_png(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.draw(), str(path))
        return path


def _init_pygame(headless: bool) -> None:
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    pygame.font.init()
    pygame.display.set_caption("CRT-Pass touch")


def run_ui(cfg: dict, *, sim: bool = False, display: str = "auto", headless: bool = False,
           input_path: str | None = None, screenshot_dir: str | None = None,
           frames: int | None = None) -> int:
    if screenshot_dir:
        # keep screenshot runs from writing calibration into the caller's cwd
        work = Path(screenshot_dir) / "_work"
        cfg = dict(cfg)
        cfg["paths"] = dict(cfg["paths"])
        cfg["paths"]["work"] = str(work)
        cfg["paths"]["calibration"] = str(work / "calibration.npz")
    # Resolve the display mode before opening windows. labwc needs pygame up
    # first so both SDL2 surfaces can be created without pygame.display.set_mode
    # (that call owns a single window and would drop the CRT surface).
    from ..display.routing import choose_display_mode
    mode = choose_display_mode(display, sim or cfg["backend"]["display"] == "simulator",
                               headless or bool(screenshot_dir))
    host = None
    if mode == "labwc":
        from ..display.crt_window import DualWindowHost
        from ..display.labwc import prepare_wayland_env
        prepare_wayland_env()
        _init_pygame(False)
        layout = __import__("crtpass.display.routing", fromlist=["resolve_layout"]).resolve_layout(cfg)
        host = DualWindowHost(layout["crt_size"], layout["touch_size"],
                              crt_pos=layout["crt_pos"], ui_pos=layout["touch_pos"])
        session = UiSession(cfg, sim=sim, display_mode="labwc", headless=False,
                            input_path=input_path, crt_host=host)
    else:
        session = UiSession(cfg, sim=sim, display_mode=display, headless=headless,
                            input_path=input_path)
        _init_pygame(session.headless)

    screen = None
    if host is None:
        if session.headless:
            screen = pygame.display.set_mode((T.UI_W, T.UI_H))
        else:
            os.environ["SDL_VIDEO_WINDOW_POS"] = "80,80"
            screen = pygame.display.set_mode((T.UI_W, T.UI_H))

    app = TouchApp(session)
    clock = pygame.time.Clock()
    fps = float(cfg["ui"].get("preview_fps", 24))
    n = 0
    try:
        if screenshot_dir:
            _write_screenshots(app, Path(screenshot_dir))
            return 0
        while app.running:
            for event in pygame.event.get():
                app.handle_event(event)
            app.tick_preview()
            surf = app.draw()
            if host is not None:
                host.present_ui(surf)
            else:
                screen.blit(surf, (0, 0))
                pygame.display.flip()
            # ALIGN/CALIB target the configured live rate (default 24 fps).
            live = app.mode in ("ALIGN", "CALIB")
            clock.tick(fps if live else min(fps, 15.0))
            n += 1
            if frames is not None and n >= frames:
                break
    finally:
        session.close()
        if host is not None:
            host.close()
        pygame.quit()
    return 0


def _write_screenshots(app: TouchApp, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    app.tick_preview()
    for mode, name in (("ALIGN", "ui_align_800x480.png"),
                       ("CALIB", "ui_calib_800x480.png"),
                       ("TONE", "ui_tone_800x480.png"),
                       ("RUN", "ui_run_800x480.png")):
        app.set_mode(mode)
        for _ in range(2):
            app.tick_preview()
        if mode == "CALIB":
            app.session.run_geometry_calibration()
            app.tick_preview()
        if mode == "TONE":
            app.session.run_tone_calibration()
            app.tick_preview()
        if mode == "RUN":
            # seed the monitor with a mid-run snapshot so the layout preview is readable
            import time
            app.session.show_pattern("grid")
            app.tick_preview()
            app.session.monitor.start(time.monotonic() - 12.0, total_frames=24, passes_per_frame=3)
            app.session.monitor.note_pass(time.monotonic(), 7, 1, "G",
                                          source=app.session.pattern,
                                          capture=app.session.last_preview)
            app.session.last_source = app.session.pattern
            app.session.last_capture = app.session.last_preview
        path = app.save_png(out / name)
        log.info("wrote %s", path)
