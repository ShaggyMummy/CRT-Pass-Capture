"""Dark studio theme and 800×480 layout constants for the 7-inch panel."""
from __future__ import annotations

UI_W = 800
UI_H = 480
TAB_H = 48
STATUS_H = 32
CONTENT_Y = TAB_H
CONTENT_H = UI_H - TAB_H - STATUS_H

# Finger-friendly minimum hit target on the 154×86 mm panel (~5.2 px/mm).
HIT = 48

BG = (10, 12, 14)
PANEL = (20, 24, 28)
PANEL_ALT = (28, 34, 38)
LINE = (48, 56, 60)
TEXT = (232, 234, 228)
MUTED = (138, 146, 148)
ACCENT = (126, 214, 92)     # CRT phosphor green
AMBER = (230, 180, 56)
DANGER = (220, 72, 64)
OK = (80, 200, 120)
WHITE = (245, 246, 242)
BLACK = (0, 0, 0)

TABS = ("CAMERA", "ALIGN", "CALIB", "TONE", "RUN", "CLIPS")
EXIT_W = 72
TAB_W = (UI_W - EXIT_W) // len(TABS)
