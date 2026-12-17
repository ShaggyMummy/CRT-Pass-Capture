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


def rectify(img: np.ndarray, H: np.ndarray, layout: Layout) -> np.ndarray:
    """Warp a camera image into display coordinates."""
    return cv2.warpPerspective(img.astype(np.float32), H, (layout.width, layout.height),
                               flags=cv2.INTER_LINEAR)
