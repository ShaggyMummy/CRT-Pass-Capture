"""Pass planner: which grayscale images to show for each source frame.

A pass maps an RGB source frame (float32, [0, 1]) to one grayscale image.
v0 implements R, G and B. CMY, LUMA and the planned CRT ALPHA (matte) pass are
registered as names but raise NotImplementedError until implemented.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def _channel(i: int) -> Callable[[np.ndarray], np.ndarray]:
    return lambda rgb: rgb[..., i].astype(np.float32)


def _todo(name: str) -> Callable[[np.ndarray], np.ndarray]:
    def f(rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError(f"pass {name} is planned but not implemented in v0")
    return f


# Planned:
#   C/M/Y  : cyan = 1-R, magenta = 1-G, yellow = 1-B (or filter-based separations)
#   LUMA   : Rec.709 weighted sum
#   ALPHA  : CRT matte pass. Capture the CRT showing a black field (room light and
#            lens flare only) and the same frame's content; the difference isolates
#            emitted CRT light from reflections, giving a keyable matte of the screen.
PASS_FUNCS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "R": _channel(0),
    "G": _channel(1),
    "B": _channel(2),
    "C": _todo("C"),
    "M": _todo("M"),
    "Y": _todo("Y"),
    "LUMA": _todo("LUMA"),
    "ALPHA": _todo("ALPHA"),
}


@dataclass(frozen=True)
class PassStep:
    frame_index: int
    pass_name: str
    image: np.ndarray  # float32 grayscale [0, 1], source resolution


def plan_passes(sequence: list[str]) -> list[str]:
    """Validate and normalise a configured pass sequence."""
    seq = [str(p).upper() for p in sequence]
    if not seq:
        raise ValueError("pass sequence is empty")
    for p in seq:
        if p not in PASS_FUNCS:
            raise ValueError(f"unknown pass {p!r}; known: {sorted(PASS_FUNCS)}")
    if len(set(seq)) != len(seq):
        raise ValueError(f"duplicate passes in sequence {seq}")
    return seq


def frame_steps(frame_index: int, rgb: np.ndarray, sequence: list[str]) -> list[PassStep]:
    """All pass steps for one source frame, in display order."""
    return [PassStep(frame_index, p, PASS_FUNCS[p](rgb)) for p in sequence]


def plan_total_steps(n_frames: int, sequence: list[str]) -> int:
    return n_frames * len(sequence)
