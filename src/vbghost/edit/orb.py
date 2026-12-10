"""Dithered halftone orb: a slowly rotating shaded sphere rendered as an ordered-dither dot
field (scanline-like rows of small dots) in blues, with sparse warm orange dots.

The sphere is evaluated on a coarse cell grid (one dot per cell), so a frame costs a few ms."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from vbghost.edit.light_style import bgr, blend_alpha

CELL = 6  # px per dot cell
BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                   np.float32) + 0.5) / 16.0


@dataclass(frozen=True)
class OrbState:
    cx: float
    cy: float
    r: float
    opacity: float

    def lerp(self, o: "OrbState", u: float) -> "OrbState":
        return OrbState(*(a + (b - a) * u for a, b in
                          zip((self.cx, self.cy, self.r, self.opacity),
                              (o.cx, o.cy, o.r, o.opacity))))


@lru_cache(maxsize=1)
def _blobs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    c = rng.normal(size=(18, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    o = rng.normal(size=(6, 3))
    o /= np.linalg.norm(o, axis=1, keepdims=True)
    return c.astype(np.float32), o.astype(np.float32)


@lru_cache(maxsize=8)
def _noise(n: int) -> np.ndarray:
    return np.random.default_rng(11).random((n, n)).astype(np.float32)


@lru_cache(maxsize=8)
def _haze(n: int) -> np.ndarray:
    """Soft pale-blue glow behind the dots (alpha, (n*CELL)^2)."""
    import cv2
    s = n * CELL
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    d = np.hypot(xx - s / 2 + s * 0.08, yy - s / 2 + s * 0.08) / (s / 2)
    a = np.clip(1.0 - d, 0, 1) ** 1.5 * 0.22
    return cv2.GaussianBlur(a, (0, 0), s * 0.04)


@lru_cache(maxsize=4)
def _stamp() -> np.ndarray:
    """Dot shape inside one cell: a slightly wide rounded dot -> faint horizontal scanlines."""
    s = np.zeros((CELL, CELL), np.float32)
    yy, xx = np.mgrid[0:CELL, 0:CELL].astype(np.float32)
    d = ((xx - (CELL - 1) / 2) / 2.3) ** 2 + ((yy - (CELL - 1) / 2) / 1.7) ** 2
    s[:] = np.clip(1.6 - d, 0, 1)
    return s


@lru_cache(maxsize=8)
def _grid(n: int) -> tuple[np.ndarray, ...]:
    """Unit-disc cell grid: x, y (y up), z, radius and inside mask."""
    c = (np.arange(n, dtype=np.float32) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(c, -c)
    rr = np.sqrt(x * x + y * y)
    inside = rr < 1.0
    z = np.sqrt(np.clip(1 - rr * rr, 0, 1))
    return x, y, z, rr, inside


def _rot(theta: float, tilt: float = 0.38) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]], np.float32)
    ca, sa = np.cos(tilt), np.sin(tilt)
    rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]], np.float32)
    return rx @ ry


def orb_layer(r_px: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """(colour BGR (s, s, 3), alpha (s, s)) for an orb of radius r_px at rotation theta."""
    n = max(int(round(2 * r_px / CELL)), 8)
    x, y, z, rr, inside = _grid(n)
    nrm = np.stack([x, y, z], -1)
    light = np.array([-0.55, 0.62, 0.56], np.float32)
    light /= np.linalg.norm(light)
    lam = np.clip(nrm @ light, 0, 1)
    p = nrm @ _rot(theta).T  # surface point in the sphere's own frame
    blobs, warm = _blobs()
    tex = np.exp((p @ blobs.T - 1.0) / 0.10).sum(-1)
    tex = np.clip(tex / 1.4, 0, 1)
    hot = np.exp((p @ warm.T - 1.0) / 0.05).max(-1)
    s = np.clip(0.05 + 0.95 * lam ** 0.8 + 0.30 * (tex - 0.4) - 0.15 * rr ** 4, 0, 1)
    dens = 0.14 + 0.84 * (1 - s) ** 1.15
    dens *= np.clip((1.0 - rr) / 0.10, 0, 1) * inside  # dissolve at the rim
    by = np.tile(BAYER4, (n // 4 + 1, n // 4 + 1))[:n, :n]
    on = (dens > by).astype(np.float32)
    dark, mid, pale = bgr("#2350c8"), bgr("#5b8fe6"), bgr("#b9d3f4")
    k = s[..., None]
    col = np.where(k > 0.55, mid + (pale - mid) * ((k - 0.55) / 0.45),
                   dark + (mid - dark) * (k / 0.55))
    rnd = _noise(n)
    orange = inside & (rr < 0.95) & (rnd < 0.006 + 0.07 * hot)
    col = np.where(orange[..., None], bgr("orange"), col)
    on = np.maximum(on, orange.astype(np.float32) * (rr < 0.97))
    st = _stamp()
    alpha = np.kron(on, st)
    colour = np.repeat(np.repeat(col, CELL, 0), CELL, 1)
    return colour.astype(np.float32), alpha.astype(np.float32)


def draw_orb(frame: np.ndarray, state: OrbState, t: float) -> None:
    """Draw the orb (in place). Rotation and a gentle bob are functions of time only."""
    if state.opacity <= 0.003 or state.r < 8:
        return
    theta = 0.16 * t
    col, a = orb_layer(state.r, theta)
    s = a.shape[0]
    cx = state.cx + 14 * np.sin(t * 0.21)
    cy = state.cy + 10 * np.sin(t * 0.17 + 1.0)
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    fh, fw = frame.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, fw), min(y0 + s, fh)
    if xb <= xa or yb <= ya:
        return
    hz = _haze(s // CELL)[ya - y0:yb - y0, xa - x0:xb - x0, None] * state.opacity
    reg = frame[ya:yb, xa:xb]
    reg *= 1.0 - hz
    reg += hz * bgr("#cfe0f7")
    aa = a[ya - y0:yb - y0, xa - x0:xb - x0, None] * state.opacity
    reg *= 1.0 - aa
    reg += aa * col[ya - y0:yb - y0, xa - x0:xb - x0]


__all__ = ["OrbState", "draw_orb", "orb_layer", "blend_alpha"]
