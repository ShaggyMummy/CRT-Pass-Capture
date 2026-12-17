import numpy as np
import pytest

from crtpass.layout import Layout
from crtpass.marker import MARKER_CELLS, decode_cells, decode_frame, encode


def test_roundtrip_all_passes():
    for p in ["R", "G", "B", "C", "M", "Y", "LUMA", "ALPHA"]:
        for f in [0, 1, 23, 65535, 1_048_575]:
            cells = encode(p, f)
            assert len(cells) == MARKER_CELLS
            r = decode_cells([float(c) for c in cells])
            assert r.ok and r.pass_name == p and r.frame_index == f


def test_checksum_detects_flipped_bit():
    cells = encode("G", 1234)
    cells[10] ^= 1
    r = decode_cells([float(c) for c in cells])
    assert not r.ok and "checksum" in r.reason


def test_low_contrast_rejected():
    r = decode_cells([0.5] * MARKER_CELLS)
    assert not r.ok


def test_levels_and_offset_tolerated():
    cells = encode("B", 99)
    vals = [0.1 + 0.3 * c for c in cells]  # black 0.1, white 0.4
    r = decode_cells(vals)
    assert r.ok and r.pass_name == "B" and r.frame_index == 99


def test_encode_errors():
    with pytest.raises(ValueError):
        encode("Q", 0)
    with pytest.raises(ValueError):
        encode("R", -1)


def test_marker_drawn_and_read_from_frame():
    lay = Layout()
    frame = lay.compose(np.full((240, 320), 0.7, np.float32), encode("G", 42), (320, 240))
    r = decode_frame(frame, lay)
    assert r.ok and (r.pass_name, r.frame_index) == ("G", 42)
