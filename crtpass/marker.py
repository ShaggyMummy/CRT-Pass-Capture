"""Pass-verification marker: a strip of black/white cells encoding what is on screen.

Cell layout (default 30 cells):
  [0]      black reference
  [1]      white reference
  [2..3]   sync bits 1, 0
  [4..6]   pass id (3 bits, MSB first)
  [7..26]  frame index (20 bits, MSB first; up to ~1,048,575 frames)
  [27..29] checksum (sum of the 23 payload bits mod 8)

The two reference cells give a local black/white level, so decoding survives
exposure offsets, gamma and flat-field differences.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .layout import Layout

PASS_IDS = {"R": 0, "G": 1, "B": 2, "C": 3, "M": 4, "Y": 5, "LUMA": 6, "ALPHA": 7}
ID_PASSES = {v: k for k, v in PASS_IDS.items()}

N_PASS_BITS = 3
N_FRAME_BITS = 20
N_CHECK_BITS = 3
MARKER_CELLS = 2 + 2 + N_PASS_BITS + N_FRAME_BITS + N_CHECK_BITS  # 30
MAX_FRAME_INDEX = (1 << N_FRAME_BITS) - 1


def _int_to_bits(value: int, n: int) -> list[int]:
    return [(value >> (n - 1 - i)) & 1 for i in range(n)]


def _bits_to_int(bits: list[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def encode(pass_name: str, frame_index: int) -> list[int]:
    """Return the list of cell values (0/1) for a pass and frame."""
    if pass_name not in PASS_IDS:
        raise ValueError(f"unknown pass {pass_name!r}")
    if not 0 <= frame_index <= MAX_FRAME_INDEX:
        raise ValueError(f"frame index {frame_index} out of range")
    payload = _int_to_bits(PASS_IDS[pass_name], N_PASS_BITS) + _int_to_bits(frame_index, N_FRAME_BITS)
    check = _int_to_bits(sum(payload) % 8, N_CHECK_BITS)
    return [0, 1, 1, 0] + payload + check


@dataclass
class MarkerReading:
    ok: bool
    pass_name: str | None = None
    frame_index: int | None = None
    reason: str = ""
    contrast: float = 0.0


def decode_cells(values: list[float], min_contrast: float = 0.15) -> MarkerReading:
    """Decode sampled cell brightness values (any linear scale)."""
    if len(values) != MARKER_CELLS:
        return MarkerReading(False, reason=f"expected {MARKER_CELLS} cells, got {len(values)}")
    black, white = float(values[0]), float(values[1])
    contrast = white - black
    if contrast < min_contrast:
        return MarkerReading(False, reason="reference contrast too low", contrast=contrast)
    thr = (black + white) / 2.0
    bits = [1 if v > thr else 0 for v in values]
    if bits[2:4] != [1, 0]:
        return MarkerReading(False, reason="bad sync bits", contrast=contrast)
    payload = bits[4:4 + N_PASS_BITS + N_FRAME_BITS]
    check = bits[4 + N_PASS_BITS + N_FRAME_BITS:]
    if sum(payload) % 8 != _bits_to_int(check):
        return MarkerReading(False, reason="checksum mismatch", contrast=contrast)
    pid = _bits_to_int(payload[:N_PASS_BITS])
    frame = _bits_to_int(payload[N_PASS_BITS:])
    return MarkerReading(True, ID_PASSES.get(pid), frame, contrast=contrast)


def sample_cells(rectified: np.ndarray, layout: Layout) -> list[float]:
    """Average brightness of each marker cell in a frame warped back to display space."""
    vals = []
    for x, y, w, h in layout.marker_cells:
        pad = max(1, w // 4)
        patch = rectified[y + h // 4:y + h - h // 4, x + pad:x + w - pad]
        vals.append(float(np.mean(patch)) if patch.size else 0.0)
    return vals


def decode_frame(rectified: np.ndarray, layout: Layout, min_contrast: float = 0.15) -> MarkerReading:
    return decode_cells(sample_cells(rectified, layout), min_contrast=min_contrast)
