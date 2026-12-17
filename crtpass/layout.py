"""Screen layout shared by the display side, the marker codec and calibration.

The CRT frame is split into:
  * four corner fiducials (white squares) used to find the screen and compute a
    homography,
  * a marker strip along the top edge that encodes the pass id and frame index,
  * the content area where the grayscale pass image is drawn (letterboxed).

All coordinates are in display pixels (x, y, w, h) and scale with the display size.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Layout:
    width: int = 720
    height: int = 480
    margin: int = 10          # gap from screen edge to fiducials
    fiducial: int = 36        # fiducial square side
    marker_bits: int = 30     # total cells in the marker strip (incl. 2 refs + 2 sync)

    @property
    def fiducial_rects(self) -> list[tuple[int, int, int, int]]:
        """Corner squares in order TL, TR, BR, BL."""
        m, f, W, H = self.margin, self.fiducial, self.width, self.height
        return [
            (m, m, f, f),
            (W - m - f, m, f, f),
            (W - m - f, H - m - f, f, f),
            (m, H - m - f, f, f),
        ]

    @property
    def fiducial_centers(self) -> np.ndarray:
        return np.array([[x + w / 2.0, y + h / 2.0] for x, y, w, h in self.fiducial_rects],
                        dtype=np.float32)

    @property
    def marker_rect(self) -> tuple[int, int, int, int]:
        """Strip between the two top fiducials."""
        m, f = self.margin, self.fiducial
        x0 = m + f + m
        x1 = self.width - m - f - m
        return (x0, m, x1 - x0, f)

    @property
    def marker_cells(self) -> list[tuple[int, int, int, int]]:
        x, y, w, h = self.marker_rect
        cw = w / self.marker_bits
        return [(int(round(x + i * cw)), y, int(round(cw)), h) for i in range(self.marker_bits)]

    @property
    def content_rect(self) -> tuple[int, int, int, int]:
        m, f = self.margin, self.fiducial
        x0 = m + f + m
        y0 = m + f + m
        x1 = self.width - m - f - m
        y1 = self.height - m - f - m
        return (x0, y0, x1 - x0, y1 - y0)

    def fit_content(self, src_w: int, src_h: int) -> tuple[int, int, int, int]:
        """Largest rect with the source aspect ratio centered in the content area."""
        cx, cy, cw, ch = self.content_rect
        scale = min(cw / src_w, ch / src_h)
        w, h = int(round(src_w * scale)), int(round(src_h * scale))
        return (cx + (cw - w) // 2, cy + (ch - h) // 2, w, h)

    # ---- drawing helpers -------------------------------------------------
    def blank(self) -> np.ndarray:
        """Black frame (the background around content and markers)."""
        return np.zeros((self.height, self.width), dtype=np.float32)

    def draw_fiducials(self, frame: np.ndarray) -> None:
        for x, y, w, h in self.fiducial_rects:
            frame[y:y + h, x:x + w] = 1.0

    def compose(self, content: np.ndarray | None, marker_cells: list[int] | None,
                src_size: tuple[int, int] | None = None) -> np.ndarray:
        """Build a full display frame: fiducials + optional marker + optional content.

        content: float32 grayscale in [0, 1]; src_size is (w, h) of the source frame.
        """
        frame = self.blank()
        self.draw_fiducials(frame)
        if marker_cells is not None:
            for (x, y, w, h), bit in zip(self.marker_cells, marker_cells):
                # small gap between cells so blur does not merge neighbours
                pad = max(1, w // 6)
                frame[y:y + h, x + pad:x + w - pad] = 1.0 if bit else 0.0
        if content is not None:
            sw, sh = src_size or (content.shape[1], content.shape[0])
            x, y, w, h = self.fit_content(sw, sh)
            resized = cv2.resize(content.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA
                                 if w < content.shape[1] else cv2.INTER_LINEAR)
            frame[y:y + h, x:x + w] = np.clip(resized, 0.0, 1.0)
        return frame
