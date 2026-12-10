"""Pure geometry / timing helpers for the ghost-digger video (no drawing, no I/O)."""
from __future__ import annotations

import numpy as np

from vbghost.geometry.court import apply_h


def ease(x: np.ndarray | float) -> np.ndarray:
    """Smoothstep easing on [0, 1] (clipped outside): 0 -> 0, 1 -> 1, zero slope at both ends."""
    u = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def offset_scale(t: np.ndarray | int, t0: int, c: int) -> np.ndarray:
    """Fraction of the contact offset applied at frame ``t``: eased 0 -> 1 over ``t0..c``,
    1 from contact on. ``c <= t0`` gives 1 everywhere (no ramp possible)."""
    tt = np.asarray(t, dtype=float)
    if c <= t0:
        return np.ones_like(tt)
    return ease((tt - t0) / float(c - t0))


def ghost_track(actual: np.ndarray, offset: np.ndarray, t0: int, c: int) -> np.ndarray:
    """Ghost floor positions [T, 2]: ``actual[t] + offset_scale(t) * offset`` up to contact,
    then held at the contact value. ``actual`` [T, 2] may hold NaN rows (untracked frames).
    If ``actual[c]`` is NaN the hold uses the last finite ghost before contact."""
    a = np.asarray(actual, dtype=float)
    off = np.asarray(offset, dtype=float).reshape(1, 2)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"actual must be [T, 2], got {a.shape}")
    T = len(a)
    if not 0 <= c < T:
        raise ValueError(f"contact index {c} outside 0..{T - 1}")
    s = offset_scale(np.arange(T), t0, c)[:, None]
    g = a + s * off
    pre = g[: c + 1]
    finite = np.flatnonzero(np.isfinite(pre).all(axis=1))
    held = pre[finite[-1]] if len(finite) else np.full(2, np.nan)
    return np.vstack([pre, np.repeat(held[None], T - c - 1, axis=0)])


def smooth_track(xy: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian-weighted temporal smoothing over finite rows only; NaN rows stay NaN."""
    p = np.asarray(xy, dtype=float)
    ok = np.isfinite(p).all(axis=1)
    out = np.full_like(p, np.nan)
    idx = np.flatnonzero(ok)
    if len(idx) == 0 or sigma <= 0:
        return np.where(ok[:, None], p, np.nan)
    for j in idx:
        w = np.exp(-0.5 * ((idx - j) / sigma) ** 2)
        out[j] = (w[:, None] * p[idx]).sum(0) / w.sum()
    return out


def floor_ellipse(H_world_to_img: np.ndarray, centre: np.ndarray,
                  radius: float | tuple[float, float], n: int = 36) -> np.ndarray:
    """Image polygon [n, 2] of a floor circle (``radius`` m) or world-axis-aligned ellipse
    (``radius=(rx, ry)``: X and Y semi-axes, m) seen through a homography."""
    r = np.broadcast_to(np.asarray(radius, dtype=float), (2,))
    if not (np.isfinite(r).all() and (r > 0).all()) or n < 3:
        raise ValueError("radius must be > 0 and n >= 3")
    a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    ring = np.asarray(centre, dtype=float)[None] + r * np.stack([np.cos(a), np.sin(a)], -1)
    return apply_h(H_world_to_img, ring)


def local_scale(H_world_to_img: np.ndarray, pt: np.ndarray, eps: float = 0.05) -> float:
    """Image pixels per floor metre at world point ``pt`` (sqrt |det J| of the mapping)."""
    p = np.asarray(pt, dtype=float)
    q = apply_h(H_world_to_img, np.stack([p, p + [eps, 0.0], p + [0.0, eps]]))
    J = np.column_stack([(q[1] - q[0]) / eps, (q[2] - q[0]) / eps])
    return float(np.sqrt(abs(np.linalg.det(J))))


def dashed_segments(pts: np.ndarray, dash: float = 10.0, gap: float = 7.0) -> list[np.ndarray]:
    """Split an image polyline into dash pieces of ~``dash`` px separated by ``gap`` px.
    NaN points break the line."""
    p = np.asarray(pts, dtype=float)
    out: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    pos, on = 0.0, True
    for a, b in zip(p[:-1], p[1:]):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            if len(cur) > 1:
                out.append(np.array(cur))
            cur, pos, on = [], 0.0, True
            continue
        seg = float(np.hypot(*(b - a)))
        start = 0.0
        while seg - start > 1e-9:
            lim = dash if on else gap
            step = min(lim - pos, seg - start)
            q0, q1 = a + (b - a) * (start / seg), a + (b - a) * ((start + step) / seg)
            if on:
                cur = cur or [q0]
                cur.append(q1)
            start += step
            pos += step
            if pos >= lim - 1e-9:
                if on and len(cur) > 1:
                    out.append(np.array(cur))
                cur, pos, on = [], 0.0, not on
    if on and len(cur) > 1:
        out.append(np.array(cur))
    return out
