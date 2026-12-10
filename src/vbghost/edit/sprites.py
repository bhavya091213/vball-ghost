"""Glowing monospace text sprites, alpha compositing, easing and the dark background.

A sprite is a premultiplied BGR float image plus an alpha map (both float32, 0..1). Sprites
are cached by their parameters, so per-frame work is only the blend."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from vbghost.viz.video_draw import ROLE_HEX
from vbghost.viz3d.style import background, mono, vignette

W, H = 1920, 1080
TEXT_HEX = "#cdd6e0"
DIM_HEX = "#7b8796"
ACCENT_HEX = "#ffb347"  # landing / amber
BALL_HEX = "#ffd27f"
PALETTE = {"text": TEXT_HEX, "dim": DIM_HEX, "accent": ACCENT_HEX, "ball": BALL_HEX,
           "L": ROLE_HEX["L"], "M": ROLE_HEX["M"], "R": ROLE_HEX["R"], "white": "#f4f8fc"}


def colour(name_or_hex: str) -> tuple[int, int, int]:
    """Palette name or '#rrggbb' -> BGR tuple."""
    h = PALETTE.get(name_or_hex, name_or_hex).lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


@dataclass(frozen=True)
class Sprite:
    rgb: np.ndarray  # premultiplied BGR, float32 0..1, (h, w, 3)
    alpha: np.ndarray  # float32 0..1, (h, w)
    pad: int  # glow padding around the text box (px)

    @property
    def w(self) -> int:
        return self.rgb.shape[1]

    @property
    def h(self) -> int:
        return self.rgb.shape[0]


@lru_cache(maxsize=512)
def text_sprite(text: str, size: int, col: str = "text", glow: float = 0.55,
                spacing: float = 0.0) -> Sprite:
    """Render ``text`` in the monospace font with a soft bloom of the same colour.

    ``spacing`` adds letter spacing in units of the font size (titles)."""
    font = mono(size)
    adv = font.getlength("M") * (1.0 + spacing)
    n = max(len(text), 1)
    tw = int(adv * n if spacing else font.getlength(text)) + 2
    asc, desc = font.getmetrics()
    th = asc + desc
    pad = int(size * 1.4) + 8  # > 3 sigma of the wide halo, so no visible box edge
    img = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
    d = ImageDraw.Draw(img)
    if spacing:
        for i, ch in enumerate(text):
            d.text((pad + i * adv, pad), ch, font=font, fill=255)
    else:
        d.text((pad, pad), text, font=font, fill=255)
    core = np.asarray(img, np.float32) / 255.0
    halo = cv2.GaussianBlur(core, (0, 0), max(size * 0.16, 2.0)) * glow
    halo += cv2.GaussianBlur(core, (0, 0), max(size * 0.45, 4.0)) * glow * 0.6
    alpha = np.clip(core + halo * 0.55, 0, 1)
    c = np.array(colour(col), np.float32) / 255.0
    white = np.array([1.0, 1.0, 1.0], np.float32)
    core_col = c * 0.55 + white * 0.45  # core slightly hotter than the glow
    rgb = core[..., None] * core_col + np.clip(halo, 0, 1)[..., None] * c * (1 - core[..., None])
    return Sprite(rgb.astype(np.float32), alpha.astype(np.float32), pad)


def blit(frame: np.ndarray, sp: Sprite, x: float, y: float, opacity: float = 1.0) -> None:
    """Alpha-blend sprite into float frame (0..1, in place) with the text box's top-left at
    (x, y). Clipped to the frame; no-op when invisible."""
    if opacity <= 0.002:
        return
    x0, y0 = int(round(x)) - sp.pad, int(round(y)) - sp.pad
    fh, fw = frame.shape[:2]
    ax0, ay0 = max(x0, 0), max(y0, 0)
    ax1, ay1 = min(x0 + sp.w, fw), min(y0 + sp.h, fh)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    sx0, sy0 = ax0 - x0, ay0 - y0
    sl = (slice(sy0, sy0 + ay1 - ay0), slice(sx0, sx0 + ax1 - ax0))
    a = sp.alpha[sl][..., None] * opacity
    region = frame[ay0:ay1, ax0:ax1]
    region *= 1.0 - a
    region += sp.rgb[sl] * opacity


def text_width(text: str, size: int, spacing: float = 0.0) -> float:
    font = mono(size)
    if spacing:
        return font.getlength("M") * (1.0 + spacing) * len(text)
    return font.getlength(text)


def draw_text(frame: np.ndarray, text: str, x: float, y: float, size: int, col: str = "text",
              opacity: float = 1.0, glow: float = 0.55, spacing: float = 0.0,
              align: str = "left") -> None:
    """Draw glowing text with its top-left (align='left'), top-centre or top-right at (x, y)."""
    sp = text_sprite(text, size, col, glow, spacing)
    tw = text_width(text, size, spacing)
    if align == "center":
        x -= tw / 2
    elif align == "right":
        x -= tw
    blit(frame, sp, x, y, opacity)


def glow_line(frame: np.ndarray, p0: tuple[float, float], p1: tuple[float, float],
              col: str, opacity: float = 1.0, width: int = 2) -> None:
    """Thin anti-aliased line with a bloom halo (in place on float frame)."""
    glow_poly(frame, [p0, p1], col, opacity, width, closed=False)


def glow_poly(frame: np.ndarray, pts: list[tuple[float, float]], col: str,
              opacity: float = 1.0, width: int = 2, closed: bool = False) -> None:
    """Glowing polyline (in place on float frame)."""
    if opacity <= 0.002 or len(pts) < 2:
        return
    arr = np.asarray(pts, np.float32)
    m = 24
    x0, y0 = int(arr[:, 0].min()) - m, int(arr[:, 1].min()) - m
    x1, y1 = int(arr[:, 0].max()) + m, int(arr[:, 1].max()) + m
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    loc = np.round(arr - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(mask, [loc], closed, 255, width, cv2.LINE_AA)
    core = mask.astype(np.float32) / 255.0
    halo = cv2.GaussianBlur(core, (0, 0), 5.0) * 1.4 + cv2.GaussianBlur(core, (0, 0), 12.0)
    a = np.clip(core + halo * 0.5, 0, 1)[..., None] * opacity
    c = np.array(colour(col), np.float32) / 255.0
    rgb = (core[..., None] * (c * 0.5 + 0.5) + np.clip(halo, 0, 1)[..., None] * c) * opacity
    region = frame[y0:y1, x0:x1]
    region *= 1.0 - a
    region += np.clip(rgb, 0, 1)


def ease_out(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 1.0 - (1.0 - u) ** 3


def ease_in_out(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 3 * u * u - 2 * u * u * u


def envelope(t: float, start: float, end: float, t_in: float = 0.35,
             t_out: float = 0.25) -> tuple[float, float]:
    """(opacity, entrance progress 0..1) for an element visible on [start, end)."""
    if t < start or t >= end:
        return 0.0, 0.0
    p_in = ease_out((t - start) / t_in) if t_in > 0 else 1.0
    p_out = ease_in_out((end - t) / t_out) if t_out > 0 else 1.0
    return min(p_in, p_out), p_in


@lru_cache(maxsize=1)
def dark_bg() -> np.ndarray:
    """Near-black vignetted background, float32 0..1 (read-only)."""
    bg = background((W, H)).astype(np.float32) / 255.0
    bg.setflags(write=False)
    return bg


def finish(frame: np.ndarray) -> np.ndarray:
    """Float frame -> uint8 BGR with the subtle global vignette."""
    out = np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return vignette(out, 0.22)


@lru_cache(maxsize=8)
def scrim(kind: str) -> np.ndarray:
    """Darkening maps (float32, H x W x 1, multiply) used under text over footage."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "bottom":
        m = np.clip((y - 760) / 260, 0, 1) ** 1.4 * 0.78
    elif kind.startswith("band"):  # "band" or "band:<centre y>"
        cy = float(kind.split(":")[1]) if ":" in kind else 470.0
        m = np.exp(-((y - cy) / 170) ** 2) * 0.62
    elif kind == "top":
        m = np.clip((260 - y) / 260, 0, 1) ** 1.4 * 0.6
    else:
        raise ValueError(kind)
    out = (1.0 - m)[..., None].astype(np.float32)
    out.setflags(write=False)
    return out
