"""Calibration: geometry (homography from corner fiducials) and flat-field.

Sequence:
  1. show a white content field (fiducials on) -> geometry + white reference
  2. show a black content field (fiducials on) -> black reference
  3. per-pixel gain = 1 / max(white - black, eps), normalised to its median

Correction applied to every rectified capture:
  linear = clip((img - black) / (white - black), 0, 1) ** (1 / crt_gamma)   [optional gamma]
The exponent 1/gamma undoes the CRT phosphor response so pass values are linear again.
Homography, camera matrix and flat-field maps are scaled from the recorded
calibration camera size to the incoming frame (lores preview or a CAMERA-tab
resolution). Flat-field gain is clamped and warp-border pixels stay black.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import (homography_from_fiducials, rectify, rectify_with_mask,
                       scale_camera_matrix, scale_homography)
from .layout import Layout

# Flat-field gain ceiling. Dividing by near-zero (white-black) edges otherwise
# turns sensor dark noise into bright salt-and-pepper speckles.
FLAT_FIELD_GAIN_MAX = 4.0
FLAT_FIELD_DENOM_MIN = 1.0 / FLAT_FIELD_GAIN_MAX

log = logging.getLogger(__name__)


class CalibrationError(RuntimeError):
    pass


@dataclass
class Calibration:
    homography: np.ndarray          # camera -> display
    black: np.ndarray               # rectified black field
    white: np.ndarray               # rectified white field
    crt_gamma: float = 1.0
    apply_gamma: bool = True
    dist_k1: float = 0.0            # optional radial distortion (camera space)
    camera_size: tuple[int, int] | None = None  # (width, height) of captures
    tone_lut: np.ndarray | None = None         # 256-entry captured->linear map
    metrics: dict | None = None

    def camera_matrix(self, size: tuple[int, int] | None = None) -> np.ndarray:
        """Pinhole K for ``size`` (width, height), scaled from the calibration size."""
        if size is None:
            size = self.camera_size
        if size is None:
            raise CalibrationError("camera size unknown; cannot build camera matrix")
        w, h = int(size[0]), int(size[1])
        if self.camera_size:
            src_w, src_h = int(self.camera_size[0]), int(self.camera_size[1])
            K_src = np.array([[src_w, 0, src_w / 2.0], [0, src_w, src_h / 2.0], [0, 0, 1]],
                             dtype=np.float32)
            return scale_camera_matrix(K_src, (src_w, src_h), (w, h))
        return np.array([[w, 0, w / 2.0], [0, w, h / 2.0], [0, 0, 1]], dtype=np.float32)

    def homography_for(self, frame_size: tuple[int, int]) -> np.ndarray:
        """Homography scaled from the recorded calibration camera size to ``frame_size``."""
        return scale_homography(self.homography, self.camera_size, frame_size)

    def undistort(self, capture: np.ndarray) -> np.ndarray:
        """Undo a mild radial distortion before the homography, if k1 is set."""
        if not self.dist_k1 or abs(self.dist_k1) < 1e-8:
            return capture
        h, w = capture.shape[:2]
        k1 = float(self.dist_k1)
        cam = self.camera_matrix((w, h))
        dist = np.array([k1, 0, 0, 0, 0], dtype=np.float32)
        return cv2.undistort(capture.astype(np.float32), cam, dist)

    def rectify_capture(self, capture: np.ndarray, layout: Layout) -> np.ndarray:
        """Undistort (optional) then warp the camera image into display space."""
        warped, mask = self.rectify_capture_masked(capture, layout)
        self._valid_mask = mask
        return warped

    def rectify_capture_masked(self, capture: np.ndarray, layout: Layout
                               ) -> tuple[np.ndarray, np.ndarray]:
        """Rectify and return the valid-pixel mask for out-of-bounds samples."""
        und = self.undistort(capture)
        h, w = und.shape[:2]
        H = self.homography_for((w, h))
        return rectify_with_mask(und, H, layout)

    def _maps_for(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Resize flat-field maps to the rectified frame if calibration size differs."""
        h, w = int(shape[0]), int(shape[1])
        black = np.asarray(self.black, dtype=np.float32)
        white = np.asarray(self.white, dtype=np.float32)
        if black.shape != (h, w):
            black = cv2.resize(black, (w, h), interpolation=cv2.INTER_LINEAR)
        if white.shape != (h, w):
            white = cv2.resize(white, (w, h), interpolation=cv2.INTER_LINEAR)
        return black, white

    def correct(self, rectified: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        img = np.asarray(rectified, dtype=np.float32)
        if img.ndim == 3:
            img = img[..., :3].mean(axis=2)
        black, white = self._maps_for(img.shape[:2])
        denom = np.maximum(white - black, FLAT_FIELD_DENOM_MIN)
        gain = np.minimum(1.0 / denom, FLAT_FIELD_GAIN_MAX)
        lin = np.clip((img - black) * gain, 0.0, 1.0)
        if self.tone_lut is not None:
            idx = np.clip(np.round(lin * 255.0), 0, 255).astype(np.int32)
            lin = self.tone_lut[idx]
        elif self.apply_gamma and self.crt_gamma and self.crt_gamma != 1.0:
            lin = lin ** (1.0 / self.crt_gamma)
        if mask is not None:
            m = np.asarray(mask, dtype=np.float32)
            if m.shape != lin.shape:
                m = cv2.resize(m, (lin.shape[1], lin.shape[0]), interpolation=cv2.INTER_NEAREST)
            lin = np.where(m > 0.5, lin, 0.0)
        return lin.astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"crt_gamma": self.crt_gamma, "dist_k1": float(self.dist_k1),
                "camera_size": list(self.camera_size) if self.camera_size else None,
                "metrics": self.metrics or {}}
        payload = dict(homography=self.homography, black=self.black, white=self.white,
                       meta=json.dumps(meta))
        if self.tone_lut is not None:
            payload["tone_lut"] = np.asarray(self.tone_lut, dtype=np.float32)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path, apply_gamma: bool = True) -> "Calibration":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        size = meta.get("camera_size")
        lut = z["tone_lut"] if "tone_lut" in z.files else None
        return cls(z["homography"], z["black"], z["white"], float(meta.get("crt_gamma", 1.0)),
                   apply_gamma, float(meta.get("dist_k1", 0.0)),
                   tuple(size) if size else None, lut, meta.get("metrics") or None)


def _field_check(cap: np.ndarray, layout: Layout, level: float):
    """Reject stale calibration captures: find the fiducials, rectify and compare
    the content area brightness with the field we asked for."""
    H = homography_from_fiducials(cap, layout)
    if H is None:
        return False, "fiducials not found"
    rect = rectify(cap, H, layout)
    x, y, w, h = layout.content_rect
    inner = rect[y + h // 4:y + 3 * h // 4, x + w // 4:x + 3 * w // 4]
    fx, fy, fw, fh = layout.fiducial_rects[0]
    fid = float(np.median(rect[fy + 4:fy + fh - 4, fx + 4:fx + fw - 4]))
    val = float(np.median(inner)) / max(fid, 1e-3)
    if level > 0.5 and val < 0.5:
        return False, f"white field looks dark ({val:.2f})"
    if level < 0.5 and val > 0.5:
        return False, f"black field looks bright ({val:.2f})"
    return True, "ok"


def _capture_field(strategy, layout: Layout, level: float) -> np.ndarray:
    frame = layout.blank()
    layout.draw_fiducials(frame)
    x, y, w, h = layout.content_rect
    frame[y:y + h, x:x + w] = level
    # Calibration fields carry no pass marker, so check the field brightness instead.
    return strategy.acquire(frame, lambda cap: _field_check(cap, layout, level),
                            f"calibration {level}")


def calibrate(strategy, layout: Layout, crt_gamma: float = 1.0, apply_gamma: bool = True,
              average: int = 2) -> Calibration:
    whites, blacks = [], []
    H = None
    camera_size = None
    for _ in range(max(1, average)):
        wcap = _capture_field(strategy, layout, 1.0)
        if camera_size is None:
            camera_size = (int(wcap.shape[1]), int(wcap.shape[0]))
        if H is None:
            H = homography_from_fiducials(wcap, layout)
            if H is None:
                raise CalibrationError("could not find the four corner fiducials in the white field")
        whites.append(rectify(wcap, H, layout))
        blacks.append(rectify(_capture_field(strategy, layout, 0.0), H, layout))
    white = np.mean(whites, axis=0).astype(np.float32)
    black = np.mean(blacks, axis=0).astype(np.float32)
    x, y, w, h = layout.content_rect
    if float(np.median(white[y:y + h, x:x + w] - black[y:y + h, x:x + w])) < 0.02:
        raise CalibrationError("white and black fields are too similar; check exposure/CRT")
    log.info("calibration ok (gamma %.2f, apply=%s)", crt_gamma, apply_gamma)
    return Calibration(H, black, white, crt_gamma, apply_gamma, camera_size=camera_size)


def identity_calibration(layout: Layout) -> Calibration:
    """No correction: used when calibration is disabled (simulator tests only)."""
    return Calibration(np.eye(3, dtype=np.float32),
                       np.zeros((layout.height, layout.width), np.float32),
                       np.ones((layout.height, layout.width), np.float32), 1.0, False)


def uniformity_metric(white: np.ndarray, black: np.ndarray, layout: Layout) -> float:
    """1 − (std/mean) of the content-area (white − black) field. 1.0 is perfectly flat."""
    x, y, w, h = layout.content_rect
    field = (white - black)[y:y + h, x:x + w]
    mean = float(np.mean(field))
    if mean <= 1e-4:
        return 0.0
    return float(max(0.0, 1.0 - float(np.std(field)) / mean))


def reprojection_rmse(src: np.ndarray, dst: np.ndarray, H: np.ndarray) -> float:
    """RMS pixel error of ``src`` points mapped by homography H onto ``dst``."""
    src = np.asarray(src, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.asarray(dst, dtype=np.float32).reshape(-1, 2)
    if len(src) == 0:
        return float("inf")
    proj = cv2.perspectiveTransform(src, H).reshape(-1, 2)
    err = np.linalg.norm(proj - dst, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def estimate_radial_k1(camera_pts: np.ndarray, display_pts: np.ndarray, H: np.ndarray,
                       image_size: tuple[int, int]) -> float:
    """Cheap one-parameter radial fit: search k1 that minimises homography RMSE.

    ``H`` maps camera pixels to display pixels. A small |k1| is typical of a
    well-aligned CRT capture; larger values flag lens / tube curvature.
    """
    w, h = image_size
    cam = np.array([[w, 0, w / 2.0], [0, w, h / 2.0], [0, 0, 1]], dtype=np.float32)
    pts = np.asarray(camera_pts, dtype=np.float32).reshape(-1, 1, 2)
    best_k, best_err = 0.0, reprojection_rmse(camera_pts, display_pts, H)
    for k1 in np.linspace(-0.4, 0.4, 17):
        dist = np.array([k1, 0, 0, 0, 0], dtype=np.float32)
        und = cv2.undistortPoints(pts, cam, dist, P=cam).reshape(-1, 2)
        # refit H after undistorting the observed points
        H2, _ = cv2.findHomography(und, np.asarray(display_pts, dtype=np.float32), method=0)
        if H2 is None:
            continue
        err = reprojection_rmse(und, display_pts, H2)
        if err < best_err:
            best_k, best_err = float(k1), err
    return best_k


def geometry_from_charuco(capture: np.ndarray, layout: Layout
                          ) -> tuple[np.ndarray | None, dict]:
    """Homography + metrics from a ChArUco capture. Falls back to fiducials."""
    from .patterns import charuco_object_points, detect_charuco

    info: dict = {"method": "charuco", "corners": 0, "rmse": None}
    detected = detect_charuco(capture)
    H = None
    if detected is not None:
        cam_pts, ids = detected
        obj = charuco_object_points(ids, width=layout.width, height=layout.height, layout=layout)
        # drop ids that were not on the reference board (mapped to 0,0)
        keep = np.linalg.norm(obj, axis=1) > 1.0
        cam_pts, obj = cam_pts[keep], obj[keep]
        info["corners"] = int(len(cam_pts))
        if len(cam_pts) >= 6:
            H, _ = cv2.findHomography(cam_pts, obj, method=0)
            if H is not None:
                info["rmse"] = reprojection_rmse(cam_pts, obj, H)
                info["k1"] = estimate_radial_k1(cam_pts, obj, H, (capture.shape[1], capture.shape[0]))
    if H is None:
        H = homography_from_fiducials(capture, layout)
        info["method"] = "fiducials"
        if H is not None:
            from .geometry import find_fiducials
            pts = find_fiducials(capture, layout)
            if pts is not None:
                info["rmse"] = reprojection_rmse(pts, layout.fiducial_centers, H)
                info["corners"] = 4
    return H, info


def evaluate_calibration(calib: Calibration, layout: Layout,
                         rmse_limit: float = 4.0, uniformity_min: float = 0.55) -> dict:
    """Pass/fail summary used by the touchscreen calibration tab."""
    uni = uniformity_metric(calib.white, calib.black, layout)
    metrics = dict(calib.metrics or {})
    rmse = metrics.get("rmse")
    reasons = []
    if rmse is not None and rmse > rmse_limit:
        reasons.append(f"reprojection RMSE {rmse:.2f}px > {rmse_limit:.1f}px")
    if uni < uniformity_min:
        reasons.append(f"uniformity {uni:.2f} < {uniformity_min:.2f}")
    x, y, w, h = layout.content_rect
    contrast = float(np.median(calib.white[y:y + h, x:x + w] - calib.black[y:y + h, x:x + w]))
    if contrast < 0.02:
        reasons.append("white/black contrast too low")
    metrics.update({"uniformity": uni, "contrast": contrast, "ok": not reasons,
                    "reasons": reasons})
    return metrics
