"""Full-frame cards on the dark background: findings (headline / big number / one line /
optional figure inset) and the closing card. Paper figures are light-background PNGs; they are
converted to a dark look by inverting lightness in Lab (hues kept) and framed with a glowing
rounded border."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from vbghost.edit.lower_thirds import SAFE_X
from vbghost.edit.sprites import (H, W, colour, dark_bg, draw_text, ease_out, glow_line,
                                  glow_poly)


@lru_cache(maxsize=8)
def dark_figure(path: str, crops: tuple[tuple[int, int], ...], width: int) -> np.ndarray:
    """Load a paper figure, stack the given row ranges, invert lightness, resize to width.

    Returns float32 BGR 0..1 (read-only)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    parts = [img[a:b] for a, b in crops] if crops else [img]
    img = np.vstack(parts)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = 14 + (255 - lab[..., 0]) * 0.86  # white paper -> near black, ink -> light
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 1.15  # keep hue, slightly richer on dark
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    h = int(round(out.shape[0] * width / out.shape[1]))
    out = cv2.resize(out, (width, h), interpolation=cv2.INTER_AREA)
    f = out.astype(np.float32) / 255.0
    f.setflags(write=False)
    return f


def rounded_rect(x0: float, y0: float, x1: float, y1: float, r: float) -> list[tuple]:
    pts: list[tuple] = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90),
                       (x0 + r, y0 + r, 180)):
        for a in np.linspace(np.radians(a0), np.radians(a0 + 90), 8):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return pts


def inset(frame: np.ndarray, fig: np.ndarray, x: int, y: int, opacity: float,
          col: str = "dim") -> None:
    """Place a dark figure with a rounded glowing border (in place)."""
    if opacity <= 0.002:
        return
    h, w = fig.shape[:2]
    pad = 14
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, W), min(y + h + pad, H)
    region = frame[y0:y1, x0:x1]
    panel = np.full_like(region, 0.0)
    panel[:] = np.array(colour("#0d1118"), np.float32) / 255.0
    region[:] = region * (1 - opacity) + panel * opacity
    hh, ww = min(h, y1 - y), min(w, x1 - x)
    sub = frame[y:y + hh, x:x + ww]
    sub[:] = sub * (1 - opacity) + fig[:hh, :ww] * opacity
    glow_poly(frame, rounded_rect(x0, y0, x1 - 1, y1 - 1, 16), col, opacity * 0.9, 1, closed=True)


def _stagger(t_local: float, delay: float, dur: float = 0.45) -> float:
    return ease_out((t_local - delay) / dur)


def finding_card(t_local: float, spec: dict, root: Path) -> np.ndarray:
    """Render a finding card at local time t_local (seconds since the card started)."""
    frame = dark_bg().copy()
    accent = spec.get("colour", "accent")
    fig = spec.get("figure")
    big_size = 132 if fig else 168
    if fig:
        top = 106
    else:  # centre the text block vertically
        block = 69 + (100 if spec.get("headline") else 0) + int(big_size * 1.18) \
            + 52 * len(spec.get("lines", []))
        top = int((H - block) / 2) - 20
    k = _stagger(t_local, 0.0, 0.35)
    glow_line(frame, (SAFE_X, top + 14), (SAFE_X + 60 * k, top + 14), accent, k, 2)
    draw_text(frame, spec.get("kicker", ""), SAFE_X + 78, top, 24, "dim", k, glow=0.2)
    y = top + 69
    if spec.get("headline"):
        p = _stagger(t_local, 0.08)
        draw_text(frame, spec["headline"], SAFE_X + (1 - p) * 30, y, 52, "white", p, glow=0.4)
        y += 100
    p = _stagger(t_local, 0.2)
    draw_text(frame, spec["big"], SAFE_X + (1 - p) * 40, y, big_size, accent, p, glow=0.85)
    y += int(big_size * 1.18)
    p = _stagger(t_local, 0.32)
    for i, line in enumerate(spec.get("lines", [])):
        draw_text(frame, line, SAFE_X + (1 - p) * 30, y + i * 52, 34, "text" if i == 0 else "dim",
                  p, glow=0.3)
    y += 52 * len(spec.get("lines", []))
    if fig:
        crops = tuple(tuple(c) for c in fig.get("crops", []))
        img = dark_figure(str(root / fig["path"]), crops, int(fig.get("width", 1500)))
        fx = int(fig.get("x", (W - img.shape[1]) // 2))
        fy = int(fig.get("y", y + 30))
        p = _stagger(t_local, 0.4, 0.5)
        inset(frame, img, fx, int(fy + (1 - p) * 20), p)
        if fig.get("note"):
            draw_text(frame, fig["note"], fx, fy + img.shape[0] + 22, 20, "dim", p, glow=0.15)
    return frame


def closing_card(t_local: float, spec: dict) -> np.ndarray:
    """Closing line(s) centred, small print at the bottom."""
    frame = dark_bg().copy()
    lines = spec.get("lines", [])
    cols = spec.get("colours", ["white"] * len(lines))
    y = 380
    for i, (line, c) in enumerate(zip(lines, cols)):
        p = _stagger(t_local, 0.15 * i, 0.5)
        draw_text(frame, line, W / 2, y + (1 - p) * 24, 76, c, p, glow=0.75, align="center")
        y += 112
    p = _stagger(t_local, 0.45, 0.5)
    glow_line(frame, (W / 2 - 160 * p, y + 30), (W / 2 + 160 * p, y + 30), "accent", p, 2)
    sy = H - 160
    for i, line in enumerate(spec.get("small", [])):
        draw_text(frame, line, W / 2, sy + i * 38, 26, "dim", p, glow=0.15, align="center")
    return frame
