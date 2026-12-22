"""Finding the CRT screen in a camera image and warping it back to display space."""
from __future__ import annotations

import cv2
import numpy as np

from .layout import Layout


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
                    dtype=np.float32)


def find_fiducials(img: np.ndarray, layout: Layout) -> np.ndarray | None:
    """Locate the four corner squares. Returns their centers (TL, TR, BR, BL) or None.

    Fiducials are bright squares separated from the content by a black margin, so
    they show up as compact bright blobs even when the content is full white.
    """
    g = img.astype(np.float32)
    lo, hi = float(g.min()), float(np.percentile(g, 99.9))
    if hi - lo < 0.05:
        return None
    mask = (g > lo + 0.5 * (hi - lo)).astype(np.uint8)
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = g.shape
    # expected fiducial area, allowing for perspective and scale differences
    scale = (W / layout.width) * (H / layout.height)
    exp_area = layout.fiducial * layout.fiducial * scale
    cands = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if not (0.15 * exp_area <= area <= 4.0 * exp_area):
            continue
        if max(w, h) > 3.0 * min(w, h):  # not square-ish
            continue
        if area < 0.45 * w * h:  # not filled
            continue
        cands.append(cent[i])
    if len(cands) < 4:
        return None
    cands = np.array(cands, dtype=np.float32)
    # pick the candidate closest to each image corner
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    chosen = []
    for c in corners:
        j = int(np.argmin(np.linalg.norm(cands - c, axis=1)))
        chosen.append(cands[j])
    chosen = np.array(chosen, dtype=np.float32)
    if len({tuple(p) for p in chosen}) != 4:
        return None
    return _order_corners(chosen)


def homography_from_fiducials(img: np.ndarray, layout: Layout) -> np.ndarray | None:
    """Homography mapping camera pixels -> display pixels, or None if not found."""
    pts = find_fiducials(img, layout)
    if pts is None:
        return None
    return cv2.getPerspectiveTransform(pts, layout.fiducial_centers)


def scale_homography(H: np.ndarray, src_size: tuple[int, int] | None,
                     dst_size: tuple[int, int]) -> np.ndarray:
    """Rescale a camera→display homography from ``src_size`` to ``dst_size``.

    ``src_size`` / ``dst_size`` are ``(width, height)``. A point in the destination
    frame is mapped back into the calibration camera space, then through ``H``.
    """
    H = np.asarray(H, dtype=np.float64)
    if src_size is None:
        return H.astype(np.float32)
    sw, sh = int(src_size[0]), int(src_size[1])
    dw, dh = int(dst_size[0]), int(dst_size[1])
    if sw <= 0 or sh <= 0 or (sw == dw and sh == dh):
        return H.astype(np.float32)
    # dst pixel (x, y) corresponds to src pixel (x * sw/dw, y * sh/dh)
    S = np.array([[sw / float(dw), 0.0, 0.0],
                  [0.0, sh / float(dh), 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return (H @ S).astype(np.float32)


def scale_camera_matrix(K: np.ndarray, src_size: tuple[int, int],
                        dst_size: tuple[int, int]) -> np.ndarray:
    """Scale a pinhole camera matrix from ``src_size`` to ``dst_size``."""
    K = np.asarray(K, dtype=np.float64).copy()
    sw, sh = int(src_size[0]), int(src_size[1])
    dw, dh = int(dst_size[0]), int(dst_size[1])
    if sw <= 0 or sh <= 0 or (sw == dw and sh == dh):
        return K.astype(np.float32)
    sx, sy = dw / float(sw), dh / float(sh)
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] *= sx
    K[1, 2] *= sy
    return K.astype(np.float32)


def rectify(img: np.ndarray, H: np.ndarray, layout: Layout) -> np.ndarray:
    """Warp a camera image into display coordinates. Out-of-bounds pixels are black."""
    warped, _ = rectify_with_mask(img, H, layout)
    return warped


def rectify_with_mask(img: np.ndarray, H: np.ndarray, layout: Layout
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Warp into display space and return a valid-pixel mask (1 = sampled, 0 = OOB)."""
    src = np.asarray(img, dtype=np.float32)
    size = (int(layout.width), int(layout.height))
    warped = cv2.warpPerspective(src, np.asarray(H, dtype=np.float32), size,
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.ones(src.shape[:2], dtype=np.float32)
    mask = cv2.warpPerspective(ones, np.asarray(H, dtype=np.float32), size,
                               flags=cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = (mask > 0.5).astype(np.float32)
    warped = np.where(mask > 0.5, warped, 0.0).astype(np.float32)
    return warped, mask
