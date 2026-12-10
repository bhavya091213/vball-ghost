"""On-footage text: lower thirds (glowing rule + two lines), bottom-right captions, centred
titles and the landing gap label. All draw in place on a float frame given the global time."""
from __future__ import annotations

import numpy as np

from vbghost.edit.sprites import (W, draw_text, ease_out, envelope, glow_line, glow_poly,
                                  scrim, text_width)

SAFE_X = 150  # title-safe side margin (px)
BASE_Y = 1002  # baseline of the lowest text line (title-safe bottom ~ 1026)


def lower_third(frame: np.ndarray, t: float, start: float, end: float, line1: str,
                line2: str = "", col: str = "accent") -> None:
    """Thin glowing rule that draws out left->right, then two lines slide up and fade in."""
    op, p = envelope(t, start, end, t_in=0.45, t_out=0.3)
    if op <= 0:
        return
    x0 = SAFE_X
    s1, s2 = 34, 24
    width = max(text_width(line1, s1), text_width(line2, s2)) + 40
    rule_y = BASE_Y - 74
    grow = ease_out((t - start) / 0.4)
    glow_line(frame, (x0, rule_y), (x0 + width * grow, rule_y), col, op, 2)
    rise = (1 - ease_out((t - start - 0.1) / 0.4)) * 16
    o2 = op * ease_out((t - start - 0.15) / 0.35)
    draw_text(frame, line1, x0, rule_y + 12 + rise, s1, "white", o2, glow=0.35)
    if line2:
        o3 = op * ease_out((t - start - 0.25) / 0.35)
        draw_text(frame, line2, x0, rule_y + 56 + rise, s2, "dim", o3, glow=0.25)


def caption(frame: np.ndarray, t: float, start: float, end: float, lines: list[str],
            col: str = "text", size: int = 30, align: str = "right") -> None:
    """One to three caption lines bottom-right (or bottom-left), sliding in from the side."""
    op, p = envelope(t, start, end, t_in=0.4, t_out=0.3)
    if op <= 0:
        return
    n = len(lines)
    lh = int(size * 1.45)
    shift = (1 - p) * 40
    for i, line in enumerate(lines):
        y = BASE_Y - size - (n - 1 - i) * lh
        c = col if i == 0 else "dim"
        if align == "right":
            draw_text(frame, line, W - SAFE_X + shift, y, size, c, op, align="right")
        else:
            draw_text(frame, line, SAFE_X - shift, y, size, c, op)


def top_caption(frame: np.ndarray, t: float, start: float, end: float, lines: list[str],
                col: str = "text", size: int = 30) -> None:
    """Caption block top-left (used where the bottom is busy)."""
    op, p = envelope(t, start, end, t_in=0.4, t_out=0.3)
    if op <= 0:
        return
    lh = int(size * 1.45)
    shift = (1 - p) * 40
    for i, line in enumerate(lines):
        draw_text(frame, line, SAFE_X - shift, 92 + i * lh, size, col if i == 0 else "dim", op)


def section_tag(frame: np.ndarray, t: float, start: float, end: float, label: str) -> None:
    """Small section kicker top-left with a short glowing tick."""
    op, _ = envelope(t, start, end, t_in=0.3, t_out=0.3)
    if op <= 0:
        return
    glow_line(frame, (SAFE_X, 78), (SAFE_X + 36, 78), "accent", op, 2)
    draw_text(frame, label, SAFE_X + 52, 64, 22, "dim", op, glow=0.2)


def title(frame: np.ndarray, t: float, start: float, end: float, lines: list[str],
          sizes: list[int] | None = None, cols: list[str] | None = None,
          dim_footage: bool = True, y_centre: int = 470) -> None:
    """Centred title block over a soft dark band; large lines are letter-spaced."""
    op, p = envelope(t, start, end, t_in=0.45, t_out=0.3)
    if op <= 0:
        return
    if dim_footage:
        frame *= 1.0 - (1.0 - scrim(f"band:{int(y_centre)}")) * op
    sizes = sizes or [64] * len(lines)
    cols = cols or ["white"] * len(lines)
    total = sum(int(s * 1.35) for s in sizes)
    y = y_centre - total / 2
    for i, (line, s, c) in enumerate(zip(lines, sizes, cols)):
        pi = ease_out((t - start - 0.12 * i) / 0.45)
        sp = 0.18 if s >= 90 else 0.0
        draw_text(frame, line, W / 2, y + (1 - pi) * 22, s, c, op * pi, glow=0.7 if s >= 90 else 0.45,
                  spacing=sp, align="center")
        y += int(s * 1.35)


def gap_label(frame: np.ndarray, t: float, start: float, end: float, xy: tuple[float, float],
              gap_m: float, digger: str) -> None:
    """Amber ring at the landing point with a leader line to the gap readout."""
    op, p = envelope(t, start, end, t_in=0.4, t_out=0.3)
    if op <= 0:
        return
    x, y = xy
    r = 18 + 10 * p
    n = 40
    pts = [(x + r * np.cos(a), y + r * 0.45 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, n)]
    glow_poly(frame, pts, "accent", op, 2, closed=True)
    big = f"gap {gap_m:.1f} m"
    small = f"nearest digger ({digger}) to the landing"
    pw = max(text_width(big, 54), text_width(small, 24)) + 48
    ph = 128
    side = -1 if x > W * 0.55 else 1
    px = x + 40 if side > 0 else x - 40 - pw
    px = min(max(px, SAFE_X), W - SAFE_X - pw)
    py = PANEL_Y + (1 - p) * 14
    # dark translucent panel for legibility over the bright court
    y0, y1, x0, x1 = int(py), int(py + ph), int(px), int(px + pw)
    frame[y0:y1, x0:x1] *= 1.0 - 0.72 * op
    glow_poly(frame, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "accent", op * 0.6, 1,
              closed=True)
    anchor_x = x0 + 24 if side > 0 else x1 - 24
    glow_line(frame, (x, y - r * 0.45), (anchor_x, y1), "accent", op * 0.8, 1)
    draw_text(frame, big, x0 + 24, y0 + 14, 54, "accent", op, glow=0.7)
    draw_text(frame, small, x0 + 24, y0 + 84, 24, "text", op, glow=0.25)


PANEL_Y = 300  # top of the gap readout panel (above the court, below the score bug)
