"""Minimal pygame widgets sized for capacitive touch."""
from __future__ import annotations

from dataclasses import dataclass, field

import pygame

from . import theme as T


def _font(size: int) -> pygame.font.Font:
    return pygame.font.Font(None, size)


@dataclass
class Button:
    rect: pygame.Rect
    label: str
    action: str
    active: bool = False
    danger: bool = False
    enabled: bool = True

    def draw(self, surf: pygame.Surface) -> None:
        if not self.enabled:
            fill, fg = (32, 36, 40), T.MUTED
        elif self.danger:
            fill, fg = ((90, 28, 26) if not self.active else T.DANGER), T.WHITE
        elif self.active:
            fill, fg = T.ACCENT, T.BG
        else:
            fill, fg = T.PANEL_ALT, T.TEXT
        pygame.draw.rect(surf, fill, self.rect, border_radius=6)
        pygame.draw.rect(surf, T.LINE, self.rect, 1, border_radius=6)
        text = _font(22).render(self.label, True, fg)
        surf.blit(text, text.get_rect(center=self.rect.center))

    def hit(self, pos) -> bool:
        return self.enabled and self.rect.collidepoint(pos)


@dataclass
class Slider:
    rect: pygame.Rect
    label: str
    action: str
    value: float
    vmin: float
    vmax: float
    step: float = 0.0

    def draw(self, surf: pygame.Surface) -> None:
        pygame.draw.rect(surf, T.PANEL, self.rect, border_radius=6)
        pygame.draw.rect(surf, T.LINE, self.rect, 1, border_radius=6)
        caption = _font(18).render(f"{self.label}  {self.value:.2f}", True, T.TEXT)
        surf.blit(caption, (self.rect.x + 8, self.rect.y + 4))
        track = pygame.Rect(self.rect.x + 8, self.rect.y + self.rect.h - 16,
                            self.rect.w - 16, 8)
        pygame.draw.rect(surf, T.LINE, track, border_radius=4)
        t = 0.0 if self.vmax == self.vmin else (self.value - self.vmin) / (self.vmax - self.vmin)
        t = max(0.0, min(1.0, t))
        knob_x = int(track.x + t * track.w)
        pygame.draw.circle(surf, T.ACCENT, (knob_x, track.centery), 10)

    def hit(self, pos) -> bool:
        return self.rect.collidepoint(pos)

    def set_from_pos(self, pos) -> float:
        track_x = self.rect.x + 8
        track_w = self.rect.w - 16
        t = 0.0 if track_w <= 0 else (pos[0] - track_x) / track_w
        t = max(0.0, min(1.0, t))
        v = self.vmin + t * (self.vmax - self.vmin)
        if self.step:
            v = round(v / self.step) * self.step
        self.value = max(self.vmin, min(self.vmax, v))
        return self.value


@dataclass
class WidgetGroup:
    buttons: list[Button] = field(default_factory=list)
    sliders: list[Slider] = field(default_factory=list)

    def draw(self, surf: pygame.Surface) -> None:
        for b in self.buttons:
            b.draw(surf)
        for s in self.sliders:
            s.draw(surf)

    def click(self, pos) -> str | None:
        for b in self.buttons:
            if b.hit(pos):
                return b.action
        return None

    def drag(self, pos) -> tuple[str, float] | None:
        for s in self.sliders:
            if s.hit(pos):
                return s.action, s.set_from_pos(pos)
        return None
