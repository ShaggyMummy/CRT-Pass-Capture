"""AUTO COMP must scale a full-res calibration onto the lores preview frame."""
from __future__ import annotations

import cv2
import numpy as np

from crtpass.calibrate import Calibration, FLAT_FIELD_GAIN_MAX
from crtpass.geometry import scale_homography
from crtpass.layout import Layout
from crtpass.patterns import render_pattern


CAL_W, CAL_H = 1640, 1232
PRE_W, PRE_H = 640, 480


def _display_to_camera(layout: Layout, cam_w: int, cam_h: int) -> np.ndarray:
    src = np.float32([[0, 0], [layout.width, 0], [layout.width, layout.height], [0, layout.height]])
    mx, my = 0.08 * cam_w, 0.08 * cam_h
    dst = np.float32([
        [mx, my],
        [cam_w - mx, my + 8],
        [cam_w - mx - 12, cam_h - my],
        [mx + 10, cam_h - my - 6],
    ])
    return cv2.getPerspectiveTransform(src, dst)


def _camera_view(layout: Layout, cam_w: int, cam_h: int, noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    grid = render_pattern("grid", layout.width, layout.height, layout)
    H_d2c = _display_to_camera(layout, cam_w, cam_h)
    cam = cv2.warpPerspective(grid, H_d2c, (cam_w, cam_h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0.02)
    if noise > 0:
        rng = np.random.default_rng(3)
        cam = cam + rng.normal(0.0, noise, cam.shape).astype(np.float32)
        cam = np.clip(cam, 0.0, 1.0)
    H_c2d = np.linalg.inv(H_d2c).astype(np.float32)
    return cam.astype(np.float32), H_c2d


def _content_bbox(img: np.ndarray, thresh: float = 0.12) -> tuple[int, int, int, int]:
    mask = img > thresh
    ys, xs = np.where(mask)
    if xs.size == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def test_scale_homography_maps_lores_point_to_same_display_pixel():
    layout = Layout(720, 480)
    _, H = _camera_view(layout, CAL_W, CAL_H)
    H_small = scale_homography(H, (CAL_W, CAL_H), (PRE_W, PRE_H))
    # centre of the lores frame corresponds to centre of the calib frame
    pt_small = np.array([[[PRE_W / 2.0, PRE_H / 2.0]]], dtype=np.float32)
    pt_full = np.array([[[CAL_W / 2.0, CAL_H / 2.0]]], dtype=np.float32)
    a = cv2.perspectiveTransform(pt_small, H_small).reshape(2)
    b = cv2.perspectiveTransform(pt_full, H).reshape(2)
    assert np.allclose(a, b, atol=0.75)


def test_fullres_calibration_fills_lores_preview_and_keeps_borders_black():
    layout = Layout(720, 480)
    cam_full, H = _camera_view(layout, CAL_W, CAL_H, noise=0.01)
    cam_lores = cv2.resize(cam_full, (PRE_W, PRE_H), interpolation=cv2.INTER_AREA)

    # Mild edge falloff plus a near-zero rim: without a gain ceiling the dark
    # camera surround / OOB samples become bright salt-and-pepper speckles.
    white = np.full((layout.height, layout.width), 0.85, np.float32)
    black = np.full((layout.height, layout.width), 0.02, np.float32)
    white[:4, :] = 0.04
    white[-4:, :] = 0.04
    white[:, :4] = 0.04
    white[:, -4:] = 0.04

    calib = Calibration(H, black, white, crt_gamma=1.0, apply_gamma=False,
                        camera_size=(CAL_W, CAL_H))

    # Unscaled H on the lores frame is the reported bug: content collapses
    # into the top-left ~640/1640 of the output.
    broken = cv2.warpPerspective(cam_lores, H, (layout.width, layout.height),
                                 flags=cv2.INTER_LINEAR)
    bx, by, bw, bh = _content_bbox(broken)
    assert bw < 0.55 * layout.width
    assert bh < 0.55 * layout.height

    warped, mask = calib.rectify_capture_masked(cam_lores, layout)
    out = calib.correct(warped, mask=mask)
    x, y, w, h = _content_bbox(out)
    assert w > 0.75 * layout.width, f"warped CRT shrank to width {w}"
    assert h > 0.75 * layout.height, f"warped CRT shrank to height {h}"
    # content is centred, not parked in the top-left quadrant
    assert x < 0.15 * layout.width
    assert y < 0.15 * layout.height

    # dark camera-surround samples that landed inside the display must not
    # explode into speckles after the clamped flat-field divide
    surround = (warped < 0.06) & (mask > 0.5)
    if np.any(surround):
        assert float(np.percentile(out[surround], 99)) < 0.25


def test_out_of_bounds_warp_pixels_stay_black_after_flat_field():
    layout = Layout(720, 480)
    cam = np.full((PRE_H, PRE_W), 0.35, np.float32)
    rng = np.random.default_rng(7)
    cam = np.clip(cam + rng.normal(0.0, 0.02, cam.shape).astype(np.float32), 0.0, 1.0)
    # Shift the warp so the display corners sample outside the camera frame.
    H = np.array([[1.0, 0.0, 80.0],
                  [0.0, 1.0, 60.0],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    white = np.full((layout.height, layout.width), 0.05, np.float32)  # near-zero → high gain
    black = np.zeros((layout.height, layout.width), np.float32)
    calib = Calibration(H, black, white, 1.0, False, camera_size=(PRE_W, PRE_H))
    warped, mask = calib.rectify_capture_masked(cam, layout)
    out = calib.correct(warped, mask=mask)
    assert np.any(mask < 0.5)
    assert float(np.max(out[mask < 0.5])) == 0.0
    assert float(out[0, 0]) == 0.0
    # valid interior is allowed to be bright after the clamped gain
    assert float(np.max(out[mask > 0.5])) > 0.2


def test_flat_field_gain_is_clamped():
    layout = Layout(64, 48)
    white = np.full((48, 64), 0.001, np.float32)
    black = np.zeros((48, 64), np.float32)
    calib = Calibration(np.eye(3, dtype=np.float32), black, white, 1.0, False)
    noisy = np.full((48, 64), 0.02, np.float32)
    out = calib.correct(noisy)
    # 0.02 / 0.001 = 20× without a clamp; ceiling is FLAT_FIELD_GAIN_MAX
    assert float(np.max(out)) <= min(1.0, 0.02 * FLAT_FIELD_GAIN_MAX + 1e-5)
