"""Light editorial look for the final video: pale cream-to-ice gradient, clean sans headlines,
monospace micro-labels, white rounded cards with hairline borders and soft shadows.

Frames are float32 BGR 0..1 (H x W x 3) and are modified in place by the draw helpers. Text is
rasterised with PIL (Windows fonts) into cached alpha masks; colour is applied at blend time."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FONT_DIR = Path("C:/Windows/Fonts")
FONTS = {
    "head": "seguisb.ttf",  # Segoe UI Semibold - headlines
    "body": "segoeui.ttf",  # Segoe UI - body copy
    "light": "segoeuisl.ttf",  # Segoe UI Semilight - sub lines
    "mono": "consola.ttf",  # Consolas - eyebrows, micro labels, checklist marks
    "monob": "consolab.ttf",
}
HEX = {
    "navy": "#0f1d3a", "blue": "#2f6be0", "ink": "#33415a", "muted": "#5d6b82",
    "faint": "#8b97aa", "hair": "#dce3ec", "white": "#ffffff", "orange": "#ec8a3a",
    "strike": "#a3adbc", "shadow": "#1b2b4a", "panel": "#f4f7fb",
}
MARGIN_X = 140


def bgr(name_or_hex: str) -> np.ndarray:
    h = HEX.get(name_or_hex, name_or_hex).lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return np.array([b, g, r], np.float32)


# ------------------------------------------------------------------ easing / envelopes
def ease_out(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return 1.0 - (1.0 - u) ** 3


def ease_in_out(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def appear(t: float, start: float, end: float, t_in: float = 0.7,
           t_out: float = 0.45) -> tuple[float, float]:
    """(opacity, rise offset px) for an element shown on [start, end): fade + 22 px slide up
    on entry, plain fade on exit."""
    if t < start or t >= end:
        return 0.0, 0.0
    p = ease_out((t - start) / t_in) if t_in > 0 else 1.0
    q = ease_in_out((end - t) / t_out) if t_out > 0 else 1.0
    return min(p, q), (1.0 - p) * 22.0


# ------------------------------------------------------------------ background
@lru_cache(maxsize=1)
def background() -> np.ndarray:
    """Off-white cream (top left) to very pale ice blue (bottom right), read-only."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u = np.clip((x / W) * 0.55 + (y / H) * 0.45, 0, 1)[..., None]
    a, b = bgr("#f8f6f1"), bgr("#e8f0f9")
    img = a * (1 - u) + b * u
    img.setflags(write=False)
    return img.astype(np.float32)


# ------------------------------------------------------------------ text
@lru_cache(maxsize=32)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / FONTS[kind]
    if not path.is_file():
        raise FileNotFoundError(path)
    return ImageFont.truetype(str(path), size)


@dataclass(frozen=True)
class TextMask:
    alpha: np.ndarray  # float32 (h, w), 0..1
    x_off: int  # offset of the mask's left edge from the requested x
    y_off: int  # offset of the mask's top edge from the requested (cap-top) y
    width: float  # advance width of the text


@lru_cache(maxsize=1024)
def text_mask(text: str, kind: str, size: int, tracking: float = 0.0,
              strike: bool = False) -> TextMask:
    """Alpha mask of ``text``. ``tracking`` = extra letter spacing in em. The requested y is
    the top of the font's ascent box."""
    f = font(kind, size)
    asc, desc = f.getmetrics()
    if tracking:
        adv = [f.getlength(ch) + tracking * size for ch in text]
        width = float(sum(adv) - (tracking * size if text else 0))
    else:
        adv, width = [], float(f.getlength(text))
    pad = 4
    img = Image.new("L", (int(np.ceil(width)) + 2 * pad, asc + desc + 2 * pad), 0)
    d = ImageDraw.Draw(img)
    if tracking:
        x = float(pad)
        for ch, a in zip(text, adv):
            d.text((x, pad), ch, font=f, fill=255)
            x += a
    else:
        d.text((pad, pad), text, font=f, fill=255)
    if strike:
        ys = pad + int(round(asc * 0.62))
        lw = max(1, int(round(size * 0.07)))
        d.line([(pad, ys), (pad + width, ys)], fill=255, width=lw)
    a = np.asarray(img, np.float32) / 255.0
    a.setflags(write=False)
    return TextMask(a, -pad, -pad, width)


def text_width(text: str, kind: str, size: int, tracking: float = 0.0) -> float:
    return text_mask(text, kind, size, tracking).width


def blend_alpha(frame: np.ndarray, alpha: np.ndarray, col: np.ndarray, x: int, y: int,
                opacity: float = 1.0) -> None:
    """frame = frame * (1 - a) + col * a for a mask placed with its top-left at (x, y)."""
    if opacity <= 0.003:
        return
    h, w = alpha.shape[:2]
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, fw), min(y + h, fh)
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    if a.ndim == 2:
        a = a[..., None]
    a = a * opacity
    reg = frame[y0:y1, x0:x1]
    reg *= 1.0 - a
    reg += a * col


def draw_text(frame: np.ndarray, text: str, x: float, y: float, kind: str, size: int,
              col: str = "navy", opacity: float = 1.0, tracking: float = 0.0,
              strike: bool = False, align: str = "left") -> float:
    """Draw text with the top of its ascent box at y. Returns the advance width."""
    m = text_mask(text, kind, size, tracking, strike)
    if align == "right":
        x -= m.width
    elif align == "center":
        x -= m.width / 2
    blend_alpha(frame, m.alpha, bgr(col), int(round(x)) + m.x_off, int(round(y)) + m.y_off,
                opacity)
    return m.width


def wrap(text: str, kind: str, size: int, max_w: float) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for wd in words:
        cand = f"{cur} {wd}".strip()
        if cur and text_width(cand, kind, size) > max_w:
            lines.append(cur)
            cur = wd
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def eyebrow(frame: np.ndarray, text: str, x: float, y: float, opacity: float = 1.0,
            size: int = 21) -> None:
    """'02 / CONTEXT' style micro label: number in blue, rest in faint grey, tracked mono."""
    num, _, rest = text.partition(" / ")
    if rest:
        w = draw_text(frame, num, x, y, "mono", size, "blue", opacity, 0.18)
        w += draw_text(frame, "  /  ", x + w, y, "mono", size, "faint", opacity, 0.18)
        draw_text(frame, rest.upper(), x + w, y, "mono", size, "muted", opacity, 0.18)
    else:
        draw_text(frame, text.upper(), x, y, "mono", size, "muted", opacity, 0.18)


# ------------------------------------------------------------------ cards
@lru_cache(maxsize=64)
def round_mask(w: int, h: int, r: int) -> np.ndarray:
    """Anti-aliased rounded-rectangle coverage (h, w) float32 (4x supersampled)."""
    s = 4
    m = np.zeros((h * s, w * s), np.uint8)
    rr = r * s
    cv2.rectangle(m, (rr, 0), (w * s - rr - 1, h * s - 1), 255, -1)
    cv2.rectangle(m, (0, rr), (w * s - 1, h * s - rr - 1), 255, -1)
    for cx, cy in ((rr, rr), (w * s - rr - 1, rr), (rr, h * s - rr - 1),
                   (w * s - rr - 1, h * s - rr - 1)):
        cv2.circle(m, (cx, cy), rr, 255, -1, cv2.LINE_AA)
    out = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    out.setflags(write=False)
    return out


@lru_cache(maxsize=64)
def _border(w: int, h: int, r: int) -> np.ndarray:
    m = round_mask(w, h, r)
    inner = np.zeros_like(m)
    inner[1:-1, 1:-1] = round_mask(w - 2, h - 2, max(r - 1, 1))
    b = np.clip(m - inner, 0, 1)
    b.setflags(write=False)
    return b


@lru_cache(maxsize=64)
def _shadow(w: int, h: int, r: int, blur: int) -> np.ndarray:
    pad = blur * 3
    m = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    m[pad:pad + h, pad:pad + w] = round_mask(w, h, r)
    s = cv2.GaussianBlur(m, (0, 0), blur)
    s.setflags(write=False)
    return s


def card(frame: np.ndarray, x: float, y: float, w: int, h: int, opacity: float = 1.0,
         r: int = 22, fill: str = "white", content: np.ndarray | None = None,
         shadow: float = 1.0) -> None:
    """White rounded card with soft shadow and hairline border; optional ``content`` image
    (float BGR, exactly h x w) clipped to the rounded corners."""
    if opacity <= 0.003:
        return
    x, y = int(round(x)), int(round(y))
    if shadow > 0:
        for blur, dy, k in ((34, 22, 0.10), (8, 4, 0.06)):
            s = _shadow(w, h, r, blur)
            pad = blur * 3
            blend_alpha(frame, s, bgr("shadow"), x - pad, y - pad + dy, opacity * k * shadow)
    m = round_mask(w, h, r)
    if content is None:
        blend_alpha(frame, m, bgr(fill), x, y, opacity)
    else:
        fh, fw = frame.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, fw), min(y + h, fh)
        if x1 > x0 and y1 > y0:
            a = m[y0 - y:y1 - y, x0 - x:x1 - x][..., None] * opacity
            reg = frame[y0:y1, x0:x1]
            reg *= 1.0 - a
            reg += a * content[y0 - y:y1 - y, x0 - x:x1 - x]
    blend_alpha(frame, _border(w, h, r), bgr("hair"), x, y, opacity * 0.9)


def pill(frame: np.ndarray, x: float, y: float, label: str, value: str, opacity: float = 1.0,
         size: int = 30) -> tuple[int, int]:
    """Small white card: mono micro label above a sans value (used as lower third / readout).
    Returns (w, h)."""
    lw = text_width(label, "mono", 17, 0.18)
    vw = text_width(value, "body", size)
    w = int(max(lw, vw) + 56)
    h = int(size * 1.35 + 62)
    card(frame, x, y, w, h, opacity, r=16)
    draw_text(frame, label, x + 28, y + 20, "mono", 17, "faint", opacity, 0.18)
    draw_text(frame, value, x + 28, y + 42, "body", size, "navy", opacity)
    return w, h


def fit_crop(img: np.ndarray, w: int, h: int, cx: float | None = None,
             cy: float | None = None, zoom: float = 1.0) -> np.ndarray:
    """Crop ``img`` to aspect w:h (centred on cx, cy; zoom >= 1 crops tighter), resize to w x h,
    return float32 0..1."""
    ih, iw = img.shape[:2]
    asp = w / h
    cw, ch = (iw, iw / asp) if iw / ih < asp else (ih * asp, ih)
    cw, ch = cw / zoom, ch / zoom
    cx = iw / 2 if cx is None else cx
    cy = ih / 2 if cy is None else cy
    x0 = min(max(cx - cw / 2, 0), iw - cw)
    y0 = min(max(cy - ch / 2, 0), ih - ch)
    m = np.float32([[w / cw, 0, -x0 * w / cw], [0, h / ch, -y0 * h / ch]])
    interp = cv2.INTER_AREA if cw > w * 1.3 else cv2.INTER_LINEAR
    out = cv2.warpAffine(img, m, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    if out.dtype == np.uint8:
        return out.astype(np.float32) * (1.0 / 255.0)
    return out.astype(np.float32)


def fit_contain(img: np.ndarray, w: int, h: int, fill: str = "white") -> np.ndarray:
    """Scale ``img`` to fit inside w x h (nothing cropped) and letterbox it on ``fill``;
    return float32 0..1."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(int(round(iw * s)), 1), max(int(round(ih * s)), 1)
    interp = cv2.INTER_AREA if s < 1 / 1.3 else cv2.INTER_LINEAR
    small = cv2.resize(img, (nw, nh), interpolation=interp)
    if small.dtype == np.uint8:
        small = small.astype(np.float32) * (1.0 / 255.0)
    out = np.empty((h, w, 3), np.float32)
    out[:] = bgr(fill)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def finish(frame: np.ndarray) -> np.ndarray:
    return np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8)
