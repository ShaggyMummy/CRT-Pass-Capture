"""Closed-loop Auto-Calibrate that tunes the live CORNERS, CURVE and TONE controls.

Each stage averages several settled frames, compares the camera view with the
pattern sent to the CRT, and writes the solved values into the same sidecars
the touch UI edits by hand.
"""
from __future__ import annotations

import logging
import time
from typing import Callable

import cv2
import numpy as np

from .calibrate import Calibration, evaluate_calibration, geometry_from_charuco
from .geometry import find_fiducials, rectify
from .manual_calib import ManualCalib, apply_manual_calib
from .patterns import render_pattern
from .tone import calibrate_tone, fit_gamma, measure_step_wedge

log = logging.getLogger(__name__)

CancelFn = Callable[[], bool]


class CalibrationCancelled(RuntimeError):
    pass


def _check(cancel: CancelFn | None) -> None:
    if cancel and cancel():
        raise CalibrationCancelled("calibration cancelled")


def average_frames(grab, n: int = 4, settle_s: float = 0.02, cancel: CancelFn | None = None) -> np.ndarray:
    acc = None
    for _ in range(max(1, int(n))):
        _check(cancel)
        if settle_s > 0:
            time.sleep(settle_s)
        frame = np.asarray(grab(), dtype=np.float32)
        acc = frame if acc is None else acc + frame
    return (acc / float(max(1, int(n)))).astype(np.float32)


def match_score(capture: np.ndarray, reference: np.ndarray) -> float:
    """Normalised similarity in 0..1 after resizing to the reference."""
    ref = np.asarray(reference, dtype=np.float32)
    cap = np.asarray(capture, dtype=np.float32)
    if cap.shape != ref.shape:
        cap = cv2.resize(cap, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    cap = cap - float(cap.mean())
    ref = ref - float(ref.mean())
    denom = float(np.linalg.norm(cap) * np.linalg.norm(ref)) + 1e-6
    corr = float(np.sum(cap * ref) / denom)
    return float(np.clip(0.5 * (corr + 1.0), 0.0, 1.0))


def corner_error_px(rectified: np.ndarray, layout) -> float:
    pts = find_fiducials(rectified, layout)
    if pts is None:
        return 99.0
    expect = layout.fiducial_centers
    return float(np.sqrt(np.mean(np.sum((pts - expect) ** 2, axis=1))))


def _corner_offsets(rectified: np.ndarray, layout) -> dict:
    pts = find_fiducials(rectified, layout)
    offsets = {name: [0.0, 0.0] for name in ("TL", "TR", "BR", "BL")}
    if pts is None:
        return offsets
    expect = layout.fiducial_centers
    for i, name in enumerate(("TL", "TR", "BR", "BL")):
        offsets[name] = [float(expect[i, 0] - pts[i, 0]), float(expect[i, 1] - pts[i, 1])]
    return offsets


def _fit_curve(rectified: np.ndarray, reference: np.ndarray, manual: ManualCalib) -> ManualCalib:
    best = ManualCalib.from_dict(manual.as_dict())
    best_score = match_score(apply_manual_calib(rectified, best), reference)
    for k1 in np.linspace(-0.25, 0.25, 11):
        trial = ManualCalib.from_dict(best.as_dict())
        trial.k1 = float(k1)
        score = match_score(apply_manual_calib(rectified, trial), reference)
        if score > best_score:
            best, best_score = trial, score
    for bow_key in ("h_bow", "v_bow"):
        local = ManualCalib.from_dict(best.as_dict())
        local_score = best_score
        for bow in np.linspace(-0.12, 0.12, 7):
            trial = ManualCalib.from_dict(best.as_dict())
            setattr(trial, bow_key, float(bow))
            score = match_score(apply_manual_calib(rectified, trial), reference)
            if score > local_score:
                local, local_score = trial, score
        best, best_score = local, local_score
    return best


def _capture_rectified(session, H, frames, cancel):
    """Average unmodified camera frames and map them into display space."""
    cap = average_frames(session.grab_full, frames, cancel=cancel)
    return cap, rectify(cap, H, session.layout)


def run_closed_loop(session, *, frames: int = 3, cancel: CancelFn | None = None,
                    progress: Callable[[dict], None] | None = None) -> dict:
    """Closed-loop CRT pre-compensation.

    Patterns are sent to Composite-1 through the current CORNERS / CURVE / TONE
    pre-compensation. The camera frames and the reference pattern stay
    unmodified. Residual error updates the pre-compensation, then the pattern
    is shown again and recaptured until the raw camera view converges.
    """
    layout = session.layout
    restore = session.pattern_name or "grid"
    metrics = {"status": "running", "stage": "geometry", "method": "closed-loop"}

    def note(**kwargs):
        metrics.update(kwargs)
        if progress:
            progress(dict(metrics))

    try:
        note(stage="geometry", status="running")
        session.show_pattern("charuco")
        charuco = average_frames(session.grab_full, frames, cancel=cancel)
        H, geo = geometry_from_charuco(charuco, layout)
        if H is None:
            note(status="fail", ok=False, reasons=["could not find ChArUco or fiducials"])
            return metrics

        reference = render_pattern("grid", layout.width, layout.height, layout)
        session.show_pattern("grid")
        _cap, rect = _capture_rectified(session, H, frames, cancel)
        before_err = corner_error_px(rect, layout)
        before_match = match_score(rect, reference)

        manual = ManualCalib.from_dict(session.manual_calib.as_dict())
        # Iterate: measure residual on the unmodified camera view, update the
        # pre-compensation, re-display, and recapture.
        for _iteration in range(3):
            _check(cancel)
            offsets = _corner_offsets(rect, layout)
            for name, (dx, dy) in offsets.items():
                cx, cy = manual.corners.get(name, [0.0, 0.0])
                manual.corners[name] = [float(np.clip(cx + dx * 0.65, -80, 80)),
                                        float(np.clip(cy + dy * 0.65, -80, 80))]
            manual = _fit_curve(rect, reference, manual)
            previous = ManualCalib.from_dict(session.manual_calib.as_dict())
            prev_match = match_score(rect, reference)
            session.manual_calib = manual
            session.show_pattern("grid")
            _cap, rect = _capture_rectified(session, H, frames, cancel)
            if match_score(rect, reference) + 0.01 < prev_match:
                session.manual_calib = previous
                manual = previous
                session.show_pattern("grid")
                _cap, rect = _capture_rectified(session, H, frames, cancel)
                break
            if corner_error_px(rect, layout) < 2.0 and match_score(rect, reference) > 0.85:
                break
        session.save_manual_calib()

        note(stage="flat-field")
        session.show_pattern("white")
        white_cap = average_frames(session.grab_full, frames, cancel=cancel)
        session.show_pattern("black")
        black_cap = average_frames(session.grab_full, frames, cancel=cancel)
        # Flat-field maps are measured on the unmodified camera view, rectified
        # into display space. Geometry pre-compensation is already on the CRT.
        white = rectify(white_cap, H, layout)
        black = rectify(black_cap, H, layout)
        span = np.maximum(white - black, 1.0 / 3.5)
        white = black + span
        calib = Calibration(H, black, white, float(session.cfg["calibration"].get("crt_gamma", 2.2)),
                            bool(session.cfg["calibration"].get("apply_gamma", True)),
                            dist_k1=float(manual.k1),
                            camera_size=(int(white_cap.shape[1]), int(white_cap.shape[0])),
                            metrics=dict(geo))

        note(stage="tone")
        targets = measured = None
        for _iteration in range(3):
            _check(cancel)
            session.show_pattern("stepwedge")
            wedge_cap = average_frames(session.grab_full, frames, cancel=cancel)
            wedge = rectify(wedge_cap, H, layout)
            targets, measured = measure_step_wedge(wedge, layout)
            gamma, _rms = fit_gamma(targets, measured)
            # Pre-adjust the outgoing signal so the next camera capture moves
            # toward the ideal wedge. Camera frames themselves stay unmodified.
            session.gamma = float(np.clip(1.0 / max(gamma, 0.2), 0.4, 3.0))
            # Output tone maps (x - black) / (white - black). A high captured
            # black needs a higher outgoing black point; a low captured white
            # needs a lower outgoing white point so the CRT is driven harder.
            session.black_level = float(np.clip(float(measured[0]), 0.0, 0.4))
            session.white_level = float(np.clip(float(measured[-1]), 0.6, 1.0))
            err = float(np.mean(np.abs(np.asarray(measured) - np.asarray(targets))))
            if err < 0.06:
                break
        tone = calibrate_tone(wedge, layout)
        session.save_tone()
        calib.tone_lut = tone.lut
        calib.crt_gamma = float(tone.gamma)
        path = session.cfg["paths"]["calibration"]
        calib.save(path)
        session.calib = calib

        note(stage="verify")
        session.show_pattern("grid")
        verify_cap = average_frames(session.grab_full, frames, cancel=cancel)
        # Compare the unmodified camera view, rectified only for camera pose,
        # against the unmodified reference pattern.
        verify = rectify(verify_cap, H, layout)
        after_err = corner_error_px(verify, layout)
        after_match = match_score(verify, reference)
        tone_err = float(np.mean(np.abs(np.asarray(measured) - np.asarray(targets))))
        evaluated = evaluate_calibration(calib, layout)
        metrics.update(evaluated)
        metrics.update({
            "status": "pass" if (after_err < 8.0 and after_match > 0.55) else "fail",
            "ok": bool(after_err < 8.0 and after_match > 0.55),
            "stage": "done",
            "method": "closed-loop",
            "rmse_before": before_err,
            "rmse": after_err,
            "match_before": before_match,
            "match": after_match,
            "tone_err": tone_err,
            "gamma": session.gamma,
            "summary": (f"ERR: {before_err:.1f}px -> {after_err:.1f}px | "
                        f"MATCH: {after_match * 100:.0f}% | TONE: {tone_err:.2f}"),
        })
        session.calib_metrics = metrics
        session.tone_info = {"status": metrics["status"], "gamma": session.gamma, "rms": tone_err}
        note(**metrics)
        return metrics
    except CalibrationCancelled:
        metrics.update({"status": "cancelled", "ok": False, "stage": "cancelled"})
        session.calib_metrics = metrics
        return metrics
    except Exception as e:
        log.exception("closed-loop calibration failed")
        metrics.update({"status": "fail", "ok": False, "reasons": [str(e)]})
        session.calib_metrics = metrics
        return metrics
    finally:
        session.show_pattern(restore)
