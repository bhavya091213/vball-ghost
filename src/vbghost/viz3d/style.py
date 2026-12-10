"""Look of the 3-D replay: palette (role colours shared with the 2-D overlay), background,
bloom and monospace labels."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vbghost.viz.video_draw import ROLE, hex_bgr  # colour-blind-safe role trio, shared

BG = hex_bgr("#07090d")
LINE = hex_bgr("#dfe7f2")  # court lines
LINE_DIM = hex_bgr("#3a4656")  # metre grid
NET = hex_bgr("#c8d3e0")
BALL = hex_bgr("#ffd27f")
BALL_CORE = hex_bgr("#fff8e0")
PLAYER_EDGE = hex_bgr("#9fb3c8")
TEXT = hex_bgr("#cdd6e0")
TEXT_DIM = hex_bgr("#7b8796")
LAND = hex_bgr("#ffb347")
TEAM_DEF = hex_bgr("#8fa3b8")  # floor dots: other defenders
TEAM_ATT = hex_bgr("#8a8f96")  # floor dots: attacking team
ROLES = ROLE  # {"L": bgr, "M": bgr, "R": bgr}

FONT_FILES = ("C:/Windows/Fonts/consola.ttf", "DejaVuSansMono.ttf", "cour.ttf")
BLOOM_SCALE = 4  # bloom computed at 1/4 resolution
BLOOM_GAIN = 1.25


@lru_cache(maxsize=16)
def mono(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for f in FONT_FILES:
        if Path(f).is_file() or not Path(f).is_absolute():
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=4)
def background(size: tuple[int, int]) -> np.ndarray:
    """Near-black background with a subtle radial vignette (uint8 BGR, cached; do not mutate)."""
    W, H = size
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2)) / np.sqrt(2)
    lift = (1.0 - r) ** 2 * 10.0  # slightly brighter centre
    img = np.clip(np.array(BG, np.float32)[None, None, :] + lift[..., None] * np.array([1.0, 0.9, 0.7]),
                  0, 255).astype(np.uint8)
    img.setflags(write=False)
    return img


def vignette(img: np.ndarray, strength: float = 0.35) -> np.ndarray:
    H, W = img.shape[:2]
    return (img.astype(np.float32) * _vig_gain((W, H), strength)[..., None]).astype(np.uint8)


@lru_cache(maxsize=4)
def _vig_gain(size: tuple[int, int], strength: float) -> np.ndarray:
    W, H = size
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2)) / np.sqrt(2)
    return 1.0 - strength * np.clip(r, 0, 1) ** 2.2


def bloom(base: np.ndarray, glow: np.ndarray, gain: float = BLOOM_GAIN) -> np.ndarray:
    """Additive bloom: ``base + glow + blur(glow) * gain`` (blur at reduced resolution)."""
    H, W = base.shape[:2]
    small = cv2.resize(glow, (W // BLOOM_SCALE, H // BLOOM_SCALE), interpolation=cv2.INTER_AREA)
    b1 = cv2.GaussianBlur(small, (0, 0), 2.0)
    b2 = cv2.GaussianBlur(small, (0, 0), 7.0)
    halo = cv2.resize(cv2.addWeighted(b1, 0.6, b2, 0.8, 0), (W, H), interpolation=cv2.INTER_LINEAR)
    out = base.astype(np.int32) + glow.astype(np.int32) + (halo.astype(np.float32) * gain).astype(np.int32)
    return np.clip(out, 0, 255).astype(np.uint8)


def text_items(img: np.ndarray, items: list[tuple[str, tuple[int, int], int, tuple]],
               anchor: str = "la") -> np.ndarray:
    """Draw (text, (x, y), size, bgr) items in the monospace font; returns a new image."""
    if not items:
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, xy, size, col in items:
        d.text(xy, text, font=mono(size), fill=(int(col[2]), int(col[1]), int(col[0])), anchor=anchor)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def dim(c: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    return tuple(int(round(v * f)) for v in c)
