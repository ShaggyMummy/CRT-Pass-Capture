"""800×480 six-tab touchscreen application.

Tabs:
  CAMERA  live Picamera2 / V4L2 controls and monochrome conversion
  ALIGN   overlay, overscan and fine rotation
  CALIB   auto geometry plus manual CRT curve and corner pin
  TONE    scopes and granular tone steppers
  RUN     batch monitor; colour-bar demo when no --input is given
  CLIPS   outbox browser and 4:3 player
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pygame

from ..aspect import letterbox_rgb
from ..overlay import focus_loupe, preview_overlay, side_by_side
from ..scopes import (clipping_stats, laplacian_sharpness, luma_histogram,
                      render_histogram_rgb, render_waveform_rgb, scope_roi, waveform)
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


def _gray_rgb(luma: np.ndarray) -> np.ndarray:
    g = np.clip(np.asarray(luma, dtype=np.float32), 0, 1)
    if g.ndim == 3:
        return (g * 255).astype(np.uint8) if g.dtype != np.uint8 else g
    return np.repeat((g * 255).astype(np.uint8)[:, :, None], 3, axis=2)


class TouchApp:
    def __init__(self, session: UiSession):
        self.session = session
        self.mode = "ALIGN"
        self.opacity = 0.40
        self.invert_diff = False
        self.loupe = False
        self.calib_sub = "AUTO"
        self.corner = "TL"
        self.running = True
        self.surface = pygame.Surface((T.UI_W, T.UI_H))
        self._drag_slider = None
        self._status = "ready"
        self.camera = WidgetGroup()
        self.align = WidgetGroup()
        self.calib = WidgetGroup()
        self.tone = WidgetGroup()
        self.run = WidgetGroup()
        self.clips = WidgetGroup()
        self._ensure_widgets()

    def _group(self) -> WidgetGroup:
        return {"CAMERA": self.camera, "ALIGN": self.align, "CALIB": self.calib,
                "TONE": self.tone, "RUN": self.run, "CLIPS": self.clips}[self.mode]

    def _ensure_widgets(self) -> None:
        self.tabs = [
            Button(pygame.Rect(i * T.TAB_W, 0, T.TAB_W, T.TAB_H), name, f"tab:{name}",
                   active=(name == self.mode))
            for i, name in enumerate(T.TABS)
        ]
        self.exit_btn = Button(pygame.Rect(T.UI_W - T.EXIT_W, 0, T.EXIT_W, T.TAB_H),
                               "EXIT", "app:exit", danger=True)
        s = self.session
        cs = s.camera_settings
        # CAMERA
        self.camera = WidgetGroup()
        rows = [
            (56, "SHUT-", "cam:shut:-1", "SHUT+", "cam:shut:1"),
            (100, "ISO-", "cam:iso:-0.1", "ISO+", "cam:iso:0.1"),
            (144, "RES", "cam:res:1", "FPS", "cam:fps:1"),
            (188, "CON-", "cam:con:-0.1", "CON+", "cam:con:0.1"),
            (232, "SHP-", "cam:shp:-0.1", "SHP+", "cam:shp:0.1"),
            (276, "EV-", "cam:ev:-0.5", "EV+", "cam:ev:0.5"),
        ]
        for y, a, aa, b, ba in rows:
            self.camera.buttons += [
                Button(pygame.Rect(496, y, 64, 40), a, aa),
                Button(pygame.Rect(720, y, 64, 40), b, ba),
            ]
        self.camera.buttons += [
            Button(pygame.Rect(500, 320, 136, 40),
                   "AE: AUTO" if cs.ae_auto else "AE: MAN", "cam:ae", active=cs.ae_auto),
            Button(pygame.Rect(644, 320, 140, 40),
                   "AWB: AUTO" if cs.awb_auto else "AWB: MAN", "cam:awb", active=cs.awb_auto),
            Button(pygame.Rect(500, 364, 284, 40), f"MONO  {cs.mono}", "cam:mono"),
            Button(pygame.Rect(500, 408, 136, 36), "RST", "cam:reset"),
            Button(pygame.Rect(644, 408, 140, 36), "SAVE", "cam:save"),
        ]
        # ALIGN — pattern / DIFF hit targets stay stable
        self.align = WidgetGroup()
        names = [("GRID", "pat:grid"), ("STAR", "pat:siemens"), ("GRAD", "pat:ramp"),
                 ("BARS", "pat:focusbars"), ("CORNER", "pat:corners"), ("CHARUCO", "pat:charuco")]
        for i, (lab, act) in enumerate(names):
            # Six patterns must fit above DIFF / LOUPE. STAR stays under the
            # historical touch point used by the headless UI test.
            self.align.buttons.append(Button(pygame.Rect(528, 100 + i * 36, 256, 34), lab, act,
                                             active=s.pattern_name == act.split(":")[1]))
        self.align.buttons += [
            Button(pygame.Rect(528, 320, 124, 46), "DIFF", "toggle:diff", active=self.invert_diff),
            Button(pygame.Rect(660, 320, 124, 46), "LOUPE", "toggle:loupe", active=self.loupe),
        ]
        self.align.sliders.append(Slider(pygame.Rect(528, 372, 168, 48), "OVERLAY", "opacity",
                                         self.opacity, 0.0, 1.0))
        self.align.buttons.append(Button(pygame.Rect(704, 372, 80, 48), "SAVE", "ov:save"))
        locks = [("L", "lock:left", s.overscan.lock_left, 8),
                 ("R", "lock:right", s.overscan.lock_right, 80),
                 ("T", "lock:top", s.overscan.lock_top, 152),
                 ("B", "lock:bottom", s.overscan.lock_bottom, 224),
                 ("ROT", "lock:rotation", s.overscan.lock_rotation, 300)]
        for lab, act, locked, x in locks:
            self.align.buttons.append(Button(pygame.Rect(x, 384, 68 if lab == "ROT" else 64, 22),
                                             "LOCK" if locked else lab, act, active=locked))
        labels = [("L-", "ov:left:-2", s.overscan.lock_left), ("L+", "ov:left:2", s.overscan.lock_left),
                  ("R-", "ov:right:-2", s.overscan.lock_right), ("R+", "ov:right:2", s.overscan.lock_right),
                  ("T-", "ov:top:-2", s.overscan.lock_top), ("T+", "ov:top:2", s.overscan.lock_top),
                  ("B-", "ov:bottom:-2", s.overscan.lock_bottom), ("B+", "ov:bottom:2", s.overscan.lock_bottom)]
        for i, (lab, act, locked) in enumerate(labels):
            btn = Button(pygame.Rect(8 + i * 36, 408, 34, 36), lab, act)
            btn.enabled = not locked
            self.align.buttons.append(btn)
        step = "FINE" if s.rot_fine else "COARSE"
        rot_locked = s.overscan.lock_rotation
        self.align.buttons += [
            Button(pygame.Rect(300, 408, 36, 36), "R-", "rot:-1"),
            Button(pygame.Rect(338, 408, 36, 36), "R+", "rot:1"),
            Button(pygame.Rect(376, 408, 68, 36), step, "rot:step", active=s.rot_fine),
            Button(pygame.Rect(446, 408, 56, 36), "RST", "ov:reset"),
        ]
        self.align.buttons[-4].enabled = not rot_locked
        self.align.buttons[-3].enabled = not rot_locked
        # CALIB
        self.calib = WidgetGroup()
        for i, name in enumerate(("AUTO", "CURVE", "CORNERS")):
            self.calib.buttons.append(Button(
                pygame.Rect(516 + i * 90, 56, 86, 36), name, f"csub:{name}",
                active=self.calib_sub == name))
        if self.calib_sub == "AUTO":
            running = (s._calib_thread is not None and s._calib_thread.is_alive())
            self.calib.buttons += [
                Button(pygame.Rect(24, 360, 280, 56), "AUTO-CALIBRATE", "calib:geom"),
                Button(pygame.Rect(316, 360, 160, 56), "CANCEL", "calib:cancel", danger=True),
                Button(pygame.Rect(488, 360, 288, 56), "RELOAD FILE", "calib:reload"),
            ]
            self.calib.buttons[-3].enabled = not running
            self.calib.buttons[-2].enabled = running
        elif self.calib_sub == "CURVE":
            curve = [("K1-", "cv:k1:-0.02"), ("K1+", "cv:k1:0.02"),
                     ("K2-", "cv:k2:-0.02"), ("K2+", "cv:k2:0.02"),
                     ("HB-", "cv:h_bow:-0.02"), ("HB+", "cv:h_bow:0.02"),
                     ("VB-", "cv:v_bow:-0.02"), ("VB+", "cv:v_bow:0.02")]
            for i, (lab, act) in enumerate(curve):
                self.calib.buttons.append(Button(pygame.Rect(16 + (i % 4) * 120, 360 + (i // 4) * 44, 112, 40), lab, act))
            self.calib.buttons += [
                Button(pygame.Rect(516, 300, 128, 44), "RST", "cv:reset"),
                Button(pygame.Rect(652, 300, 132, 44), "SAVE", "cv:save"),
            ]
        else:
            for i, name in enumerate(("TL", "TR", "BL", "BR")):
                self.calib.buttons.append(Button(
                    pygame.Rect(516, 100 + i * 36, 268, 34), name, f"cn:{name}",
                    active=self.corner == name))
            self.calib.buttons += [
                Button(pygame.Rect(16, 360, 80, 44), "X-", "cnxy:x:-1"),
                Button(pygame.Rect(100, 360, 80, 44), "X+", "cnxy:x:1"),
                Button(pygame.Rect(184, 360, 80, 44), "Y-", "cnxy:y:-1"),
                Button(pygame.Rect(268, 360, 80, 44), "Y+", "cnxy:y:1"),
                Button(pygame.Rect(360, 360, 100, 44), "RST", "cn:reset"),
                Button(pygame.Rect(468, 360, 120, 44), "SAVE", "cn:save"),
            ]
        # TONE
        self.tone = WidgetGroup()
        for i, fields in enumerate((1, 2, 4, 6)):
            self.tone.buttons.append(Button(
                pygame.Rect(528, 56 + i * 42, 256, 38),
                f"{fields} FIELD  {fields}/59.94s", f"exp:{fields}",
                active=s.exposure_fields == fields))
        tone_rows = [
            (268, "black", f"BLK {s.black_level:.2f}", "tn:black:-0.02", "tn:black:0.02", 8),
            (308, "white", f"WHT {s.white_level:.2f}", "tn:white:-0.02", "tn:white:0.02", 8),
            (348, "gamma", f"GAM {s.gamma:.2f}", "tn:gamma:-0.05", "tn:gamma:0.05", 8),
            (388, "contrast", f"CON {s.contrast:.2f}", "tn:contrast:-0.05", "tn:contrast:0.05", 8),
            (268, "lift", f"LFT {s.lift:+.2f}", "tn:lift:-0.02", "tn:lift:0.02", 250),
            (308, "gain", f"GN {s.gain:.2f}", "tn:gain:-0.05", "tn:gain:0.05", 250),
            (348, "exp", f"EXP {s.exposure_fields}", "tn:exp:-1", "tn:exp:1", 250),
            (388, "iso", f"ISO {s.analogue_gain:.1f}", "tn:iso:-0.1", "tn:iso:0.1", 250),
        ]
        for y, key, label, minus, plus, x in tone_rows:
            self.tone.buttons += [
                Button(pygame.Rect(x, y, 52, 36), "-", minus),
                Button(pygame.Rect(x + 54, y, 108, 36), label, f"tnreset:{key}"),
                Button(pygame.Rect(x + 164, y, 52, 36), "+", plus),
            ]
        self.tone.buttons += [
            Button(pygame.Rect(528, 232, 256, 40), "RUN TONE CAL", "calib:tone"),
            Button(pygame.Rect(528, 280, 124, 40), "RESET", "tn:reset"),
            Button(pygame.Rect(660, 280, 124, 40), "SAVE", "tn:save"),
        ]
        # RUN — no ALIGN button
        self.run = WidgetGroup(buttons=[
            Button(pygame.Rect(16, 360, 240, 56), "START", "run:start"),
            Button(pygame.Rect(272, 360, 240, 56), "PAUSE", "run:pause"),
            Button(pygame.Rect(528, 360, 256, 56), "STOP", "run:stop", danger=True),
        ])
        # CLIPS
        self.clips = WidgetGroup(buttons=[
            Button(pygame.Rect(16, 400, 140, 40), "PREV", "clip:prev"),
            Button(pygame.Rect(164, 400, 140, 40), "PLAY", "clip:play"),
            Button(pygame.Rect(312, 400, 140, 40), "NEXT", "clip:next"),
            Button(pygame.Rect(460, 400, 140, 40), "LOOP", "clip:loop", active=s.clips.loop),
            Button(pygame.Rect(608, 400, 176, 40), "REFRESH", "clip:refresh"),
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
        if getattr(self, "exit_btn", None) is not None and self.exit_btn.hit(pos):
            self._do("app:exit")
            return
        for tab in self.tabs:
            if tab.hit(pos):
                self.set_mode(tab.label)
                return
        group = self._group()
        dragged = group.drag(pos)
        if dragged:
            self._drag_slider = dragged[0]
            self._apply_slider(dragged[0], dragged[1])
            return
        action = group.click(pos)
        if action:
            self._do(action)

    def _on_drag(self, pos) -> None:
        dragged = self._group().drag(pos)
        if dragged:
            self._apply_slider(dragged[0], dragged[1])

    def _apply_slider(self, action: str, value: float) -> None:
        if action == "opacity":
            self.opacity = value

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.session.align_border = mode == "ALIGN"
        self.session.preview_exact = mode == "CAMERA"
        if mode == "ALIGN":
            self.session.show_pattern(self.session.pattern_name or "grid")
        elif mode == "TONE":
            self.session.show_pattern("stepwedge")
        elif mode == "CALIB":
            # Never change the active pattern on tab switch, including CHARUCO.
            # Auto-Calibrate is the only path that swaps patterns, and it restores
            # the exact prior pattern when it finishes or is cancelled.
            pass
        elif mode == "CAMERA":
            self.session.show_pattern(self.session.pattern_name or "grid")
        elif mode == "CLIPS":
            self.session.clips.refresh(self.session.outbox_dir())
        self._ensure_widgets()

    def _do(self, action: str) -> None:
        try:
            self._dispatch(action)
        except Exception as e:
            log.exception("UI action %s failed", action)
            self._status = f"error: {e}"

    def _dispatch(self, action: str) -> None:
        s = self.session
        if action == "noop":
            return
        if action == "app:exit":
            self.running = False
            try:
                self.session.stop_run()
            except Exception:
                log.exception("stop on exit failed")
            return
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
        elif action == "calib:geom":
            self._status = "auto-calibrating…"
            s.start_autocal()
            self._ensure_widgets()
        elif action == "calib:cancel":
            s.cancel_autocal()
            self._status = "calibration cancelled"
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
            self._status = s._run_error or "batch run started"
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
        elif action.startswith("lock:"):
            s.toggle_lock(action.split(":", 1)[1])
            self._ensure_widgets()
        elif action.startswith("rot:"):
            if action == "rot:step":
                s.rot_fine = not s.rot_fine
            else:
                s.nudge_rotation(int(action.split(":")[1]))
            ov = s.overscan
            self._status = f"rotation {ov.rotation_deg:+.2f}°"
            self._ensure_widgets()
        elif action.startswith("cam:"):
            self._do_camera(action)
        elif action.startswith("csub:"):
            self.calib_sub = action.split(":")[1]
            self._ensure_widgets()
        elif action.startswith("cv:"):
            parts = action.split(":")
            if parts[1] == "reset":
                s.manual_calib.reset_curve()
            elif parts[1] == "save":
                path = s.save_manual_calib()
                self._status = f"curve saved {path.name}"
            else:
                s.manual_calib.nudge_curve(parts[1], float(parts[2]))
            if parts[1] != "save":
                s.refresh_crt()
            self._ensure_widgets()
        elif action.startswith("cn"):
            self._do_corners(action)
        elif action.startswith("tnreset:"):
            s.reset_tone_param(action.split(":", 1)[1])
            self._status = f"reset {action.split(':', 1)[1]}"
            self._ensure_widgets()
        elif action.startswith("tn:"):
            self._do_tone(action)
        elif action.startswith("clip:"):
            self._do_clips(action)

    def _do_camera(self, action: str) -> None:
        s = self.session
        cs = s.camera_settings
        parts = action.split(":")
        key = parts[1]
        if key == "shut":
            cs.cycle_shutter(int(parts[2]))
        elif key == "iso":
            cs.nudge_gain(float(parts[2]))
        elif key == "res":
            cs.cycle_resolution(int(parts[2]))
        elif key == "fps":
            cs.cycle_fps(int(parts[2]))
        elif key == "con":
            cs.contrast += float(parts[2]); cs.clamp()
        elif key == "shp":
            cs.sharpness += float(parts[2]); cs.clamp()
        elif key == "ev":
            cs.ev += float(parts[2]); cs.clamp()
        elif key == "ae":
            cs.ae_auto = not cs.ae_auto
        elif key == "awb":
            cs.awb_auto = not cs.awb_auto
        elif key == "mono":
            cs.cycle_mono(1)
        elif key == "reset":
            s.reset_camera_settings()
            self._status = "camera reset"
            self._ensure_widgets()
            return
        elif key == "save":
            path = s.save_camera_settings()
            self._status = f"camera saved {path.name}"
            return
        s.apply_camera_settings(cs)
        self._status = s._camera_error or f"{s.camera_settings.shutter_label}  ISO {s.camera_settings.iso}  {s.camera_settings.mono}"
        self._ensure_widgets()

    def _do_corners(self, action: str) -> None:
        s = self.session
        if action == "cn:reset":
            s.manual_calib.reset_corners()
        elif action == "cn:save":
            path = s.save_manual_calib()
            self._status = f"corners saved {path.name}"
        elif action.startswith("cn:"):
            self.corner = action.split(":")[1]
        elif action.startswith("cnxy:"):
            _, axis, delta = action.split(":")
            s.manual_calib.nudge_corner(self.corner, axis, float(delta))
        if action == "cn:reset" or action.startswith("cnxy:"):
            s.refresh_crt()
        self._ensure_widgets()

    def _do_tone(self, action: str) -> None:
        s = self.session
        parts = action.split(":")
        key = parts[1]
        if key == "reset":
            s.reset_tone()
        elif key == "save":
            path = s.save_tone()
            self._status = f"tone saved {path.name}"
        elif key == "exp":
            fields = [1, 2, 4, 6]
            idx = fields.index(s.exposure_fields) if s.exposure_fields in fields else 2
            idx = int(np.clip(idx + int(parts[2]), 0, len(fields) - 1))
            s.apply_exposure_fields(fields[idx])
        else:
            delta = float(parts[2])
            if key == "black":
                s.black_level = float(np.clip(s.black_level + delta, 0.0, 0.4))
            elif key == "white":
                s.white_level = float(np.clip(s.white_level + delta, 0.6, 1.0))
            elif key == "gamma":
                s.gamma = float(np.clip(s.gamma + delta, 0.4, 3.0))
            elif key == "contrast":
                s.contrast = float(np.clip(s.contrast + delta, 0.4, 2.0))
            elif key == "lift":
                s.lift = float(np.clip(s.lift + delta, -0.3, 0.3))
            elif key == "gain":
                s.gain = float(np.clip(s.gain + delta, 0.4, 2.0))
            elif key == "iso":
                s.apply_gain(float(np.clip(s.analogue_gain + delta, 1.0, 8.0)))
        if key != "save":
            s.refresh_crt()
        self._ensure_widgets()

    def _do_clips(self, action: str) -> None:
        s = self.session
        if action == "clip:refresh":
            s.clips.refresh(s.outbox_dir())
        elif action == "clip:play":
            s.clips.toggle_play()
        elif action == "clip:next":
            s.clips.next()
        elif action == "clip:prev":
            s.clips.prev()
        elif action == "clip:loop":
            s.clips.toggle_loop()
        self._ensure_widgets()

    def tick_preview(self) -> None:
        """Refresh the downscaled camera buffer. Skipped during a live batch run."""
        if self.mode == "RUN" and self.session.monitor.status == "running":
            return
        if self.mode == "CLIPS":
            self.session.clips.tick()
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
        if getattr(self, "exit_btn", None) is not None:
            self.exit_btn.draw(surf)
        drawers = {
            "CAMERA": self._draw_camera,
            "ALIGN": self._draw_align,
            "CALIB": self._draw_calib,
            "TONE": self._draw_tone,
            "RUN": self._draw_run,
            "CLIPS": self._draw_clips,
        }
        drawers[self.mode](surf)
        self._draw_status(surf)
        return surf

    def _draw_camera(self, surf: pygame.Surface) -> None:
        s = self.session
        preview = s.last_full if s.last_full is not None else s.last_preview
        dest = pygame.Rect(12, 56, 476, 340)
        _blit_crt(surf, _gray_rgb(preview), dest)
        pygame.draw.rect(surf, T.LINE, dest, 1)
        cs = s.camera_settings
        lines = [
            (68, cs.shutter_label),
            (112, f"ISO {cs.iso}   gain {cs.analogue_gain:.1f}"),
            (156, f"{cs.width}x{cs.height}   {cs.fps:g} fps"),
            (200, f"contrast {cs.contrast:.1f}"),
            (244, f"sharpness {cs.sharpness:.1f}"),
            (288, f"EV {cs.ev:+.1f}"),
        ]
        for y, text in lines:
            surf.blit(_font(16).render(text, True, T.TEXT), (574, y + 12))
        self.camera.draw(surf)

    def _draw_align(self, surf: pygame.Surface) -> None:
        s = self.session
        preview = s.last_preview if s.last_preview is not None else s.last_full
        overlay = preview_overlay(preview, s.pattern_preview(), s.preview_w, s.preview_h,
                                  opacity=self.opacity, invert_diff=self.invert_diff)
        dest = pygame.Rect(12, 56, 504, 248)
        _blit_crt(surf, overlay, dest)
        pygame.draw.rect(surf, T.LINE, dest, 1)
        sharp = laplacian_sharpness(preview)
        meter = pygame.Rect(12, 308, 250, 24)
        pygame.draw.rect(surf, T.PANEL, meter, border_radius=4)
        fill_w = int(min(1.0, sharp / 0.05) * (meter.w - 4))
        pygame.draw.rect(surf, T.ACCENT, (meter.x + 2, meter.y + 2, fill_w, meter.h - 4), border_radius=3)
        surf.blit(_font(20).render(f"FOCUS  {sharp:.4f}", True, T.TEXT), (meter.x + 8, meter.y + 5))
        if self.loupe:
            loupe = focus_loupe(preview, crop=40, scale=3)
            _blit_rgb(surf, loupe, pygame.Rect(380, 304, 132, 72))
        ov = s.overscan
        surf.blit(_font(18).render(
            f"OVERSCAN  L{ov.left} R{ov.right} T{ov.top} B{ov.bottom}   ROT {ov.rotation_deg:+.2f}°",
            True, T.MUTED), (12, 340))
        self.align.draw(surf)

    def _draw_calib(self, surf: pygame.Surface) -> None:
        s = self.session
        dest = pygame.Rect(16, 60, 480, 280)
        preview = s.last_preview
        overlay = preview_overlay(preview, s.pattern_preview(), s.preview_w, s.preview_h, opacity=0.35)
        _blit_crt(surf, overlay, dest)
        pygame.draw.rect(surf, T.LINE, dest, 1)
        if self.calib_sub == "AUTO":
            m = s.calib_metrics or {}
            status = str(m.get("status", "idle")).upper()
            color = T.OK if status == "PASS" else (T.DANGER if status == "FAIL" else T.AMBER)
            surf.blit(_font(32).render(status, True, color), (516, 100))
            lines = [
                f"stage   {m.get('stage', '—')}",
                f"method  {m.get('method', '—')}",
                m.get("summary") or (
                    f"RMSE    {m.get('rmse', float('nan')):.2f} px" if isinstance(m.get("rmse"), (int, float)) else "RMSE    —"),
                f"match   {m.get('match', float('nan')):.2f}" if isinstance(m.get("match"), (int, float)) else "match   —",
            ]
            for i, line in enumerate(lines):
                surf.blit(_font(20).render(line, True, T.TEXT), (516, 140 + i * 24))
        elif self.calib_sub == "CURVE":
            mc = s.manual_calib
            for i, line in enumerate((
                f"k1     {mc.k1:+.3f}",
                f"k2     {mc.k2:+.3f}",
                f"H-BOW  {mc.h_bow:+.3f}",
                f"V-BOW  {mc.v_bow:+.3f}",
            )):
                surf.blit(_font(22).render(line, True, T.TEXT), (516, 108 + i * 28))
        else:
            xy = s.manual_calib.corners.get(self.corner, [0, 0])
            surf.blit(_font(22).render(
                f"{self.corner}   X {xy[0]:+.0f}   Y {xy[1]:+.0f}", True, T.TEXT), (16, 344))
            marks = {"TL": (dest.x + 10, dest.y + 10), "TR": (dest.right - 10, dest.y + 10),
                     "BL": (dest.x + 10, dest.bottom - 10), "BR": (dest.right - 10, dest.bottom - 10)}
            for name, pt in marks.items():
                color = T.AMBER if name == self.corner else T.MUTED
                pygame.draw.circle(surf, color, pt, 8 if name == self.corner else 5, 0 if name == self.corner else 1)
        self.calib.draw(surf)

    def _draw_tone(self, surf: pygame.Surface) -> None:
        s = self.session
        # Camera view stays unmodified; tone controls pre-adjust Composite-1.
        raw = s.last_preview
        dest = pygame.Rect(12, 56, 500, 120)
        _blit_crt(surf, _gray_rgb(raw), dest)
        pygame.draw.rect(surf, T.LINE, dest, 1)
        scoped = scope_roi(raw)
        clip = clipping_stats(scoped)
        hist_rgb = render_histogram_rgb(luma_histogram(scoped, bins=64), 500, 32, clip)
        wfm_rgb = render_waveform_rgb(waveform(scoped, width=250, height=32), 500, 32)
        _blit_rgb(surf, hist_rgb, pygame.Rect(12, 180, 500, 32))
        _blit_rgb(surf, wfm_rgb, pygame.Rect(12, 214, 500, 32))
        surf.blit(_font(16).render(
            f"BLK {s.black_level:.2f}  WHT {s.white_level:.2f}  γ {s.gamma:.2f}  "
            f"CON {s.contrast:.2f}  LIFT {s.lift:+.2f}  GAIN {s.gain:.2f}",
            True, T.MUTED), (12, 248))
        self.tone.draw(surf)

    def _draw_run(self, surf: pygame.Surface) -> None:
        import time
        s = self.session
        snap = s.monitor.snapshot(time.monotonic())
        if s.last_source is not None:
            left = s.last_source
        elif not s.is_source_file(s.input_path):
            left = s.demo_frame()
        else:
            left = np.zeros((120, 160), np.float32)
        right = s.last_capture if s.last_capture is not None else s.last_preview
        surf.blit(_font(18).render("SOURCE", True, T.MUTED), (16, 52))
        surf.blit(_font(18).render("CAPTURE", True, T.MUTED), (408, 52))
        pair = side_by_side(left, right, 768, 210)
        _blit_rgb(surf, pair, pygame.Rect(16, 70, 768, 210))
        bar = pygame.Rect(16, 288, 768, 22)
        pygame.draw.rect(surf, T.PANEL, bar, border_radius=4)
        pygame.draw.rect(surf, T.ACCENT, (bar.x, bar.y, int(bar.w * snap["progress"]), bar.h),
                         border_radius=4)
        src = "DEMO BARS" if not s.is_source_file(s.input_path) else Path(s.input_path).name
        info = (f"{src}   frame {snap['frame_index']+1}/{snap['total_frames']}   "
                f"pass {snap['pass_name'] or '—'}   "
                f"ETA {snap['eta_hms']}   {snap['status']}")
        surf.blit(_font(20).render(info, True, T.TEXT), (16, 318))
        if s._run_error:
            surf.blit(_font(18).render(s._run_error[:70], True, T.DANGER), (16, 340))
        self.run.buttons[1].label = "RESUME" if s.monitor.paused else "PAUSE"
        self.run.draw(surf)

    def _draw_clips(self, surf: pygame.Surface) -> None:
        s = self.session
        clips = s.clips.clips
        if not clips:
            surf.blit(_font(24).render("No processed clips in outbox yet.", True, T.MUTED), (24, 80))
            surf.blit(_font(20).render("Finished RUN jobs appear here, newest first.", True, T.MUTED), (24, 116))
        else:
            for i, clip in enumerate(clips[:7]):
                y = 60 + i * 44
                active = i == s.clips.index
                pygame.draw.rect(surf, T.ACCENT if active else T.PANEL, (12, y, 400, 40), border_radius=4)
                color = T.BG if active else T.TEXT
                surf.blit(_font(18).render(clip.label[:42], True, color), (20, y + 10))
        dest = pygame.Rect(428, 60, 356, 268)
        _blit_crt(surf, _gray_rgb(s.clips.frame), dest)
        pygame.draw.rect(surf, T.LINE, dest, 1)
        self.clips.buttons[1].label = "PAUSE" if s.clips.playing else "PLAY"
        self.clips.draw(surf)

    def _draw_status(self, surf: pygame.Surface) -> None:
        y = T.UI_H - T.STATUS_H
        pygame.draw.rect(surf, T.PANEL, (0, y, T.UI_W, T.STATUS_H))
        mode = "SIM" if self.session.sim else "PI"
        extra = self._status
        if self.mode == "RUN":
            extra = self.session.monitor.status
        text = (f"{mode}  {self.session.display_mode}  {self.session.layout.width}x"
                f"{self.session.layout.height}  {extra}")
        surf.blit(_font(20).render(text[:70], True, T.MUTED), (10, y + 7))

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
        work = Path(screenshot_dir) / "_work"
        cfg = dict(cfg)
        cfg["paths"] = dict(cfg["paths"])
        cfg["paths"]["work"] = str(work)
        cfg["paths"]["calibration"] = str(work / "calibration.npz")
        cfg["paths"]["outbox"] = str(work / "outbox")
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
            session.poll_run()
            app.tick_preview()
            surf = app.draw()
            if host is not None:
                host.present_ui(surf)
            else:
                screen.blit(surf, (0, 0))
                pygame.display.flip()
            live = app.mode in ("CAMERA", "ALIGN", "CALIB", "CLIPS")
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
    for mode, name in (("CAMERA", "ui_camera_800x480.png"),
                       ("ALIGN", "ui_align_800x480.png"),
                       ("CALIB", "ui_calib_800x480.png"),
                       ("TONE", "ui_tone_800x480.png"),
                       ("RUN", "ui_run_800x480.png"),
                       ("CLIPS", "ui_clips_800x480.png")):
        app.set_mode(mode)
        for _ in range(2):
            app.tick_preview()
        if mode == "CALIB":
            app.session.run_geometry_calibration()
            for _ in range(4):
                app.tick_preview()
            app._ensure_widgets()
        if mode == "TONE":
            app.session.run_tone_calibration()
            app.tick_preview()
        if mode == "RUN":
            import time
            app.session.show_pattern("grid")
            app.tick_preview()
            app.session.monitor.start(time.monotonic() - 12.0, total_frames=24, passes_per_frame=3)
            app.session.monitor.note_pass(time.monotonic(), 7, 1, "G",
                                          source=app.session.demo_frame(),
                                          capture=app.session.last_preview)
            app.session.last_source = app.session.demo_frame()
            app.session.last_capture = app.session.last_preview
        path = app.save_png(out / name)
        log.info("wrote %s", path)
