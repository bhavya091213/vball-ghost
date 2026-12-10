"""Drawing primitives for the ghost-digger video (OpenCV shapes, PIL text, court inset)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vbghost.geometry.court import COURT_LENGTH, COURT_WIDTH, NET_X
from vbghost.viz.video_geom import dashed_segments


def hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


# Okabe-Ito hues (sky blue / bluish green / reddish purple), saturated for video overlay
ROLE_HEX = {"L": "#1FA8FF", "M": "#00C784", "R": "#F0459E"}
ROLE = {k: hex_bgr(v) for k, v in ROLE_HEX.items()}
BALL = hex_bgr("#E9A23B")
BALL_HEAD = hex_bgr("#FFF8B0")  # yellow-white ball highlight
PRED = hex_bgr("#FFD27F")
WHITE, BLACK, GREY = (255, 255, 255), (0, 0, 0), hex_bgr("#B9BCC2")
ACCENT = hex_bgr("#D1495B")


def lighter(c: tuple[int, int, int], f: float = 0.5) -> tuple[int, int, int]:
    return tuple(int(v + (255 - v) * f) for v in c)  # type: ignore[return-value]


def darker(c: tuple[int, int, int], f: float = 0.55) -> tuple[int, int, int]:
    return tuple(int(v * (1 - f)) for v in c)  # type: ignore[return-value]


def soft_fill(img: np.ndarray, p: np.ndarray, color, alpha: float, blur: float = 2.5
              ) -> np.ndarray:
    """Alpha-blend a filled polygon with a Gaussian-feathered edge (shadows, zones)."""
    if len(p) < 3 or not np.isfinite(p).all():
        return img
    H, W = img.shape[:2]
    pad = int(3 * blur) + 2
    x1, y1 = (np.floor(p.min(0)) - pad).astype(int)
    x2, y2 = (np.ceil(p.max(0)) + pad).astype(int)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if x1 >= x2 or y1 >= y2:
        return img
    a = np.zeros((y2 - y1, x2 - x1), np.float32)
    cv2.fillPoly(a, [_pts(p - [x1, y1])], 1.0, cv2.LINE_AA, 4)
    a = (cv2.GaussianBlur(a, (0, 0), blur) * alpha)[..., None]
    out = img.copy()
    roi = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = (roi * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
    return out


@lru_cache(maxsize=16)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def put_texts(img: np.ndarray, items: list[tuple[str, tuple[int, int], int, tuple, bool]]
              ) -> np.ndarray:
    """Draw ``(text, (x, y), size, bgr, bold)`` items with anti-aliased TrueType text."""
    if not items:
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, xy, size, bgr, bold in items:
        d.text(xy, text, font=font(size, bold), fill=(bgr[2], bgr[1], bgr[0]))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def text_width(text: str, size: int, bold: bool = False) -> int:
    return int(font(size, bold).getlength(text))


def overlay(img: np.ndarray, draw, alpha: float) -> np.ndarray:
    """Apply ``draw(layer)`` on a copy and alpha-blend it back (only changed pixels)."""
    layer = img.copy()
    draw(layer)
    changed = np.any(layer != img, axis=2)
    out = img.copy()
    out[changed] = (img[changed] * (1 - alpha) + layer[changed] * alpha).astype(np.uint8)
    return out


def _pts(p: np.ndarray) -> np.ndarray:
    return np.round(p * 16).astype(np.int32)  # 4 fractional bits for cv2 shift=4


def poly(img: np.ndarray, p: np.ndarray, color, thick: int = 1, closed: bool = False,
         filled: bool = False) -> None:
    if len(p) < 2 or not np.isfinite(p).all():
        return
    if filled:
        cv2.fillPoly(img, [_pts(p)], color, cv2.LINE_AA, 4)
    else:
        cv2.polylines(img, [_pts(p)], closed, color, thick, cv2.LINE_AA, 4)


def dashed(img: np.ndarray, p: np.ndarray, color, thick: int = 2, dash: float = 10,
           gap: float = 7) -> None:
    for seg in dashed_segments(p, dash, gap):
        poly(img, seg, color, thick)


def solid_path(img: np.ndarray, p: np.ndarray, color, thick: int = 2) -> None:
    """Polyline broken at NaN rows."""
    run: list[np.ndarray] = []
    for q in list(p) + [np.array([np.nan, np.nan])]:
        if np.isfinite(q).all():
            run.append(q)
            continue
        if len(run) > 1:
            poly(img, np.array(run), color, thick)
        run = []


def dot(img: np.ndarray, p: np.ndarray, r: int, color, edge=None) -> None:
    if not np.isfinite(p).all():
        return
    c = tuple(int(v) for v in _pts(np.asarray(p)))
    cv2.circle(img, c, r * 16, color, -1, cv2.LINE_AA, 4)
    if edge is not None:
        cv2.circle(img, c, r * 16, edge, 1, cv2.LINE_AA, 4)


def ball_glow(img: np.ndarray, p: np.ndarray, r: int = 11) -> np.ndarray:
    """Soft additive glow plus a crisp yellow-white ring (dark edge) around the ball."""
    if not np.isfinite(p).all():
        return img
    H, W = img.shape[:2]
    x, y, R = int(round(p[0])), int(round(p[1])), 4 * r
    x1, y1, x2, y2 = max(x - R, 0), max(y - R, 0), min(x + R, W), min(y + R, H)
    if x1 >= x2 or y1 >= y2:
        return img
    out = img.copy()
    glow = np.zeros((y2 - y1, x2 - x1), np.float32)
    cv2.circle(glow, (x - x1, y - y1), int(1.6 * r), 1.0, -1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), r * 0.9)[..., None] * 0.95
    roi = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = np.clip(roi + glow * (np.array(BALL_HEAD, np.float32) - roi * 0.4), 0, 255
                                ).astype(np.uint8)
    c = tuple(int(v) for v in _pts(np.asarray(p, float)))
    th = max(2, int(round(r / 4)))
    cv2.circle(out, c, (r + th) * 16, BLACK, th, cv2.LINE_AA, 4)
    cv2.circle(out, c, r * 16, BALL_HEAD, th, cv2.LINE_AA, 4)
    return out


def label(img: np.ndarray, text: str, anchor: np.ndarray, size: int = 14) -> np.ndarray:
    """Small dark-boxed label just below-right of an image point (kept inside the frame)."""
    if not np.isfinite(anchor).all():
        return img
    w = text_width(text, size, True) + 12
    H, W = img.shape[:2]
    x = int(min(max(anchor[0] + 10, 4), W - w - 4))
    y = int(min(max(anchor[1] + 16, 4), H - size - 14))  # below the point: usually open floor
    out = overlay(img, lambda L: cv2.rectangle(L, (x, y), (x + w, y + size + 10), (20, 20, 20), -1), 0.75)
    return put_texts(out, [(text, (x + 6, y + 4), size, PRED, True)])


def pill(img: np.ndarray, text: str, xy: tuple[int, int], size: int, fg, bg) -> np.ndarray:
    x, y = xy
    w = text_width(text, size, True)
    out = overlay(img, lambda L: cv2.rectangle(L, (x, y), (x + w + 20, y + size + 14), bg, -1), 0.85)
    return put_texts(out, [(text, (x + 10, y + 5), size, fg, True)])


INSET_PX_PER_M = 14.0
INSET_PAD = 10


def inset_size(scale: float = 1.0) -> tuple[int, int]:
    """(w, h) of the court inset; ``scale`` multiplies ``INSET_PX_PER_M``."""
    return (int(COURT_LENGTH * INSET_PX_PER_M * scale) + 2 * INSET_PAD,
            int(COURT_WIDTH * INSET_PX_PER_M * scale) + 2 * INSET_PAD + 16)


def inset_xy(origin: tuple[int, int], world: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """World (X, Y) -> inset pixels; X to the right, Y=0 (camera sideline) at the bottom,
    matching the broadcast view."""
    w = np.asarray(world, float)
    k = INSET_PX_PER_M * scale
    x = origin[0] + INSET_PAD + w[..., 0] * k
    y = origin[1] + 16 + INSET_PAD + (COURT_WIDTH - w[..., 1]) * k
    return np.stack([x, y], -1)


def draw_inset(img: np.ndarray, origin: tuple[int, int], actual: list[tuple[str, np.ndarray]],
               ghost: list[tuple[str, np.ndarray]], attacker: np.ndarray | None,
               arrival: np.ndarray | None, ball_floor: np.ndarray | None = None,
               scale: float = 1.0) -> np.ndarray:
    """Top-down court (world frame) with actual (hollow) and ghost (filled) diggers;
    ``scale`` enlarges the court (marker sizes grow with it)."""
    W, H = inset_size(scale)
    ixy = lambda q: inset_xy(origin, q, scale)  # noqa: E731
    mk = max(1, int(round(5 * scale)))
    x0, y0 = origin
    out = overlay(img, lambda L: cv2.rectangle(L, (x0, y0), (x0 + W, y0 + H), (28, 28, 32), -1), 0.72)
    c0, c1 = ixy(np.array([0.0, COURT_WIDTH])), ixy(np.array([COURT_LENGTH, 0.0]))
    cv2.rectangle(out, tuple(int(v) for v in c0), tuple(int(v) for v in c1), (92, 74, 50), -1)
    cv2.rectangle(out, tuple(int(v) for v in c0), tuple(int(v) for v in c1), WHITE, 1, cv2.LINE_AA)
    for xw, col, th in ((NET_X, WHITE, 2), (NET_X - 3, GREY, 1), (NET_X + 3, GREY, 1)):
        a, b = ixy(np.array([[xw, 0.0], [xw, COURT_WIDTH]]))
        cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b), col, th, cv2.LINE_AA)
    if attacker is not None:
        p = ixy(attacker)
        tri = np.array([p + [0, mk], p + [-mk, -0.8 * mk], p + [mk, -0.8 * mk]])
        poly(out, tri, GREY, filled=True)
    if arrival is not None:
        p = ixy(arrival)
        dot(out, p, max(1, mk - 1), BALL, BLACK)
    if ball_floor is not None:
        dot(out, ixy(ball_floor), 2, BALL_HEAD)
    for k, g in ghost:
        if np.isfinite(g).all():
            dot(out, ixy(g), mk, ROLE[k], BLACK)
    for k, a in actual:
        if np.isfinite(a).all():
            c = tuple(int(v) for v in _pts(ixy(a)))
            cv2.circle(out, c, mk * 16, ROLE[k], 2, cv2.LINE_AA, 4)
    return put_texts(out, [("top view - hollow: actual, filled: ghost", (x0 + 8, y0 + 3), int(round(11 * min(scale, 1.3))),
                            (230, 230, 230), False)])
