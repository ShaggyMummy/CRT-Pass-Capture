"""Geometric, focus and tone test patterns for CRT alignment and calibration.

Every generator returns a float32 grayscale frame in [0, 1] at the requested
display size. Patterns used on the CRT keep the layout fiducials when a Layout
is supplied so the existing homography finder still works.
"""
from __future__ import annotations

import cv2
import numpy as np

from .aspect import needs_dar_correction, square_pixel_size, to_framebuffer
from .layout import Layout

# Names shown on the Align tab, in cycle order.
ALIGN_PATTERNS = ("grid", "siemens", "ramp", "focusbars", "corners", "charuco")
CALIB_GEOMETRY_PATTERNS = ("charuco", "grid", "corners")
TONE_PATTERNS = ("ramp", "stepwedge", "white", "black")


def _blank(width: int, height: int, value: float = 0.0) -> np.ndarray:
    return np.full((height, width), float(value), dtype=np.float32)


def _as_layout(width: int, height: int, layout: Layout | None) -> Layout:
    return layout if layout is not None else Layout(width, height)


def _rasterize_geometry(width: int, height: int, layout: Layout | None, fiducials: bool,
                        painter) -> np.ndarray:
    """Draw geometry in square pixels, then scale to the NTSC framebuffer.

    Circles, grids and ChArUco squares stay square on a 4:3 CRT even though
    720×480 / 720×240 pixels are not square. Fiducials are stamped afterwards
    in framebuffer coordinates so the existing finder still sees them.
    """
    lay = _as_layout(width, height, layout)
    if needs_dar_correction(width, height):
        sw, sh = square_pixel_size(width, height)
        frame = to_framebuffer(painter(sw, sh, Layout(sw, sh), False), width, height)
    else:
        frame = painter(width, height, lay, False)
    if fiducials:
        lay.draw_fiducials(frame)
    return frame


def crosshair_grid(width: int, height: int, spacing: int = 40, layout: Layout | None = None,
                   fiducials: bool = True) -> np.ndarray:
    """Evenly spaced grid plus a centre crosshair and a one-pixel border."""
    return _rasterize_geometry(width, height, layout, fiducials,
                               lambda w, h, lay, _f: _crosshair_grid_raw(w, h, spacing))


def _crosshair_grid_raw(width: int, height: int, spacing: int = 40) -> np.ndarray:
    frame = _blank(width, height, 0.0)
    spacing = max(8, int(spacing))
    for x in range(0, width, spacing):
        frame[:, x] = 0.85
    for y in range(0, height, spacing):
        frame[y, :] = 0.85
    cx, cy = width // 2, height // 2
    frame[cy, :] = 1.0
    frame[:, cx] = 1.0
    # short ticks so the centre is obvious even when the grid is dense
    frame[max(0, cy - 12):min(height, cy + 13), max(0, cx - 1):min(width, cx + 2)] = 1.0
    frame[max(0, cy - 1):min(height, cy + 2), max(0, cx - 12):min(width, cx + 13)] = 1.0
    frame[0, :] = frame[-1, :] = 1.0
    frame[:, 0] = frame[:, -1] = 1.0
    return frame


def siemens_star(width: int, height: int, spokes: int = 36, layout: Layout | None = None,
                 fiducials: bool = True) -> np.ndarray:
    """Siemens star: radial spokes that merge toward the centre as focus falls."""
    return _rasterize_geometry(width, height, layout, fiducials,
                               lambda w, h, lay, _f: _siemens_star_raw(w, h, spokes))


def _siemens_star_raw(width: int, height: int, spokes: int = 36) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    ang = np.arctan2(yy - cy, xx - cx)
    star = (np.sin(ang * max(4, int(spokes))) >= 0).astype(np.float32)
    # keep a small white hub so the centre does not alias into a grey blob
    r = np.hypot(xx - cx, yy - cy)
    star[r < 4] = 1.0
    return star


def focus_bars(width: int, height: int, layout: Layout | None = None,
               fiducials: bool = True) -> np.ndarray:
    """Full-width vertical focus bars with horizontal registration bands.

    Vertical bars run edge to edge across the active frame. The top and bottom
    bands carry several full-width horizontal reference lines so overscan and
    rotation can be judged against the bezel.
    """
    frame = _blank(width, height, 0.0)
    top_h = max(28, height // 6)
    bot_h = max(28, height // 6)
    # top registration band: single lines, then 2- and 4-pixel bars
    _draw_h_band(frame, 0, top_h)
    # bottom registration band, mirrored periods
    _draw_h_band(frame, height - bot_h, height)
    y0 = top_h
    y1 = height - bot_h
    groups = (1, 2, 3, 4, 6, 8)
    # spend the whole width on the bar groups, edge to edge
    weights = [period * 18 for period in groups]
    total = sum(weights)
    x = 0
    for i, period in enumerate(groups):
        block_w = width - x if i == len(groups) - 1 else max(period * 2, int(round(width * weights[i] / total)))
        block_w = min(block_w, width - x)
        if block_w <= 0:
            break
        xs = np.arange(block_w)
        bars = ((xs // period) % 2).astype(np.float32)
        frame[y0:y1, x:x + block_w] = bars
        x += block_w
    if fiducials:
        _as_layout(width, height, layout).draw_fiducials(frame)
    return frame


def _draw_h_band(frame: np.ndarray, y0: int, y1: int) -> None:
    """Fill ``[y0, y1)`` with full-width horizontal registration lines."""
    height = y1 - y0
    if height <= 2:
        return
    # outer reference line, then repeating 1 / 2 / 4 pixel bars
    frame[y0, :] = 1.0
    frame[y1 - 1, :] = 1.0
    periods = (1, 2, 4, 1, 2)
    usable = max(1, height - 4)
    slot = max(2, usable // len(periods))
    y = y0 + 2
    for period in periods:
        yy1 = min(y1 - 2, y + slot)
        if yy1 <= y:
            break
        rows = np.arange(yy1 - y)
        frame[y:yy1, :] = ((rows // period) % 2).astype(np.float32)[:, None]
        y = yy1 + 1
        if y >= y1 - 2:
            break


def corner_borders(width: int, height: int, layout: Layout | None = None,
                   fiducials: bool = True) -> np.ndarray:
    """Active-area corner brackets and the four layout fiducials."""
    return _rasterize_geometry(width, height, layout, fiducials,
                               lambda w, h, lay, _f: _corner_borders_raw(w, h))


def _corner_borders_raw(width: int, height: int) -> np.ndarray:
    frame = _blank(width, height, 0.0)
    m = 4
    t = 3
    L = max(24, min(width, height) // 8)
    # outer border
    frame[m:m + t, m:width - m] = 1.0
    frame[height - m - t:height - m, m:width - m] = 1.0
    frame[m:height - m, m:m + t] = 1.0
    frame[m:height - m, width - m - t:width - m] = 1.0
    # thicker corner L-brackets
    for x0, y0, dx, dy in ((m, m, 1, 1), (width - m - 1, m, -1, 1),
                           (width - m - 1, height - m - 1, -1, -1), (m, height - m - 1, 1, -1)):
        xs = slice(x0, x0 + dx * L) if dx > 0 else slice(x0 + dx * L, x0 + 1)
        ys = slice(y0, y0 + dy * L) if dy > 0 else slice(y0 + dy * L, y0 + 1)
        frame[y0:y0 + dy * t if dy > 0 else y0 + dy * t:y0 + 1, xs] = 1.0
        frame[ys, x0:x0 + dx * t if dx > 0 else x0 + dx * t:x0 + 1] = 1.0
    return frame


def _charuco_board(squares_x: int = 8, squares_y: int = 6):
    """Build a ChArUco board, tolerating OpenCV 4.7+ and 5.x API differences."""
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV was built without the aruco module")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "CharucoBoard"):
        try:
            return cv2.aruco.CharucoBoard((squares_x, squares_y), 1.0, 0.75, dictionary)
        except (TypeError, cv2.error):
            pass
    if hasattr(cv2.aruco, "CharucoBoard_create"):
        return cv2.aruco.CharucoBoard_create(squares_x, squares_y, 1.0, 0.75, dictionary)
    raise RuntimeError("this OpenCV build cannot construct a CharucoBoard")


def charuco_board(width: int, height: int, layout: Layout | None = None,
                  squares: tuple[int, int] = (8, 6), fiducials: bool = True) -> np.ndarray:
    """ChArUco board letterboxed into the content area, with optional fiducials."""
    return _rasterize_geometry(
        width, height, layout, fiducials,
        lambda w, h, lay, _f: _charuco_board_raw(w, h, lay, squares))


def _charuco_board_raw(width: int, height: int, layout: Layout,
                       squares: tuple[int, int]) -> np.ndarray:
    lay = layout
    board = _charuco_board(*squares)
    x, y, w, h = lay.content_rect
    if hasattr(board, "generateImage"):
        raw = board.generateImage((w, h))
    elif hasattr(board, "draw"):
        raw = board.draw((w, h))
    else:
        raise RuntimeError("CharucoBoard has neither generateImage nor draw")
    tile = raw.astype(np.float32) / 255.0
    if tile.shape != (h, w):
        tile = cv2.resize(tile, (w, h), interpolation=cv2.INTER_NEAREST)
    frame = lay.blank()
    frame[y:y + h, x:x + w] = tile
    return frame


def grayscale_ramp(width: int, height: int, layout: Layout | None = None,
                   fiducials: bool = True) -> np.ndarray:
    """Horizontal 0→1 luma ramp across the content area."""
    lay = _as_layout(width, height, layout)
    frame = lay.blank()
    x, y, w, h = lay.content_rect
    ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)
    frame[y:y + h, x:x + w] = ramp[None, :]
    if fiducials:
        lay.draw_fiducials(frame)
    return frame


def step_wedge(width: int, height: int, steps: int = 11, layout: Layout | None = None,
               fiducials: bool = True) -> np.ndarray:
    """Vertical step-wedge from black to white (default 11 patches)."""
    lay = _as_layout(width, height, layout)
    frame = lay.blank()
    x, y, w, h = lay.content_rect
    steps = max(2, int(steps))
    edges = np.linspace(0, w, steps + 1).astype(int)
    for i in range(steps):
        level = i / (steps - 1)
        frame[y:y + h, x + edges[i]:x + edges[i + 1]] = level
    if fiducials:
        lay.draw_fiducials(frame)
    return frame


def full_field(width: int, height: int, level: float, layout: Layout | None = None,
               fiducials: bool = True) -> np.ndarray:
    """White (1.0) or black (0.0) content field used for flat-field calibration."""
    lay = _as_layout(width, height, layout)
    frame = lay.blank()
    x, y, w, h = lay.content_rect
    frame[y:y + h, x:x + w] = float(level)
    if fiducials:
        lay.draw_fiducials(frame)
    return frame


def step_wedge_rois(width: int, height: int, steps: int = 11,
                    layout: Layout | None = None) -> list[tuple[int, int, int, int]]:
    """Inner ROIs of each step-wedge patch, in display pixels (x, y, w, h)."""
    lay = _as_layout(width, height, layout)
    x, y, w, h = lay.content_rect
    steps = max(2, int(steps))
    edges = np.linspace(0, w, steps + 1).astype(int)
    rois = []
    inset_x = max(2, w // (steps * 6))
    inset_y = max(2, h // 6)
    for i in range(steps):
        x0 = x + edges[i] + inset_x
        x1 = x + edges[i + 1] - inset_x
        rois.append((x0, y + inset_y, max(1, x1 - x0), max(1, h - 2 * inset_y)))
    return rois


def render_pattern(name: str, width: int, height: int, layout: Layout | None = None) -> np.ndarray:
    """Dispatch a named pattern. Unknown names raise ValueError."""
    key = str(name).lower()
    if key in ("grid", "crosshair"):
        return crosshair_grid(width, height, layout=layout)
    if key in ("siemens", "star"):
        return siemens_star(width, height, layout=layout)
    if key in ("focusbars", "focus", "bars"):
        return focus_bars(width, height, layout=layout)
    if key in ("corners", "borders"):
        return corner_borders(width, height, layout=layout)
    if key == "charuco":
        return charuco_board(width, height, layout=layout)
    if key in ("ramp", "grad"):
        return grayscale_ramp(width, height, layout=layout)
    if key in ("stepwedge", "wedge", "steps"):
        return step_wedge(width, height, layout=layout)
    if key == "white":
        return full_field(width, height, 1.0, layout=layout)
    if key == "black":
        return full_field(width, height, 0.0, layout=layout)
    raise ValueError(f"unknown pattern {name!r}")


def detect_charuco(image: np.ndarray, squares: tuple[int, int] = (8, 6)
                   ) -> tuple[np.ndarray, np.ndarray] | None:
    """Detect ChArUco chessboard corners. Returns (corners Nx2, ids) or None."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    u8 = np.clip(gray * (255.0 if gray.dtype != np.uint8 and float(np.max(gray)) <= 1.5 else 1.0),
                 0, 255).astype(np.uint8)
    board = _charuco_board(*squares)
    corners = ids = None
    if hasattr(cv2.aruco, "CharucoDetector"):
        detector = cv2.aruco.CharucoDetector(board)
        charuco_corners, charuco_ids, _, _ = detector.detectBoard(u8)
        corners, ids = charuco_corners, charuco_ids
    else:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, "ArucoDetector"):
            marker_corners, marker_ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(u8)
        else:
            marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(u8, dictionary)
        if marker_ids is None or len(marker_ids) < 4:
            return None
        _, corners, ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, u8, board)
    if corners is None or ids is None or len(corners) < 6:
        return None
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    idv = np.asarray(ids, dtype=np.int32).reshape(-1)
    return pts, idv


def charuco_reference_map(width: int = 720, height: int = 480, layout: Layout | None = None,
                          squares: tuple[int, int] = (8, 6)) -> dict[int, np.ndarray]:
    """Detect the drawn board once and map each corner id to display pixels.

    ``generateImage`` letterboxes the board to keep square modules, so a simple
    grid formula is not accurate. Detecting the reference pattern is.
    """
    lay = _as_layout(width, height, layout)
    ref = charuco_board(lay.width, lay.height, layout=lay, squares=squares, fiducials=False)
    detected = detect_charuco(ref, squares=squares)
    if detected is None:
        return {}
    pts, ids = detected
    return {int(i): pts[k] for k, i in enumerate(ids.reshape(-1))}


def charuco_object_points(ids: np.ndarray, squares: tuple[int, int] = (8, 6),
                          width: int = 720, height: int = 480,
                          layout: Layout | None = None) -> np.ndarray:
    """Map ChArUco corner ids to display-pixel coordinates of the drawn board."""
    ref = charuco_reference_map(width, height, layout, squares)
    obj = []
    missing = []
    for i in np.asarray(ids).reshape(-1):
        key = int(i)
        if key in ref:
            obj.append(ref[key])
        else:
            missing.append(key)
            obj.append((0.0, 0.0))
    if missing and not ref:
        raise RuntimeError("could not detect the reference ChArUco board")
    return np.asarray(obj, dtype=np.float32)
