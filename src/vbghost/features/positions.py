"""World / canonical player positions from box bottom-centres and per-frame homographies.

- Homographies: ``H [41,3,3]`` with an ``ok [41]`` mask. :func:`fill_homographies`
  replaces each non-ok frame by the nearest ok frame's H (ties -> earlier frame).
- Raw tracks: the box bottom-centre of frame ``i`` mapped through ``H[i]``.
- Smoothed tracks: NaN-aware [1, 2, 1] / 4 kernel over time (a NaN frame stays NaN;
  missing neighbours are dropped and the weights renormalised).
- Airborne handling (a jumping player's box bottom is not on the floor):
  * :func:`takeoff_index` - the frame with the lowest box bottom (largest image y,
    latest on ties) in a window before contact; used for the attacker (window
    ``c-8 .. c-1``) and blockers (``c-8 .. c``).
  * :func:`ground_index` - used for every other anchor (diggers at ``c`` and ``c-5``,
    roles at ``c``): the frame itself, unless its box bottom has risen above the
    window's running maximum by more than ``rise_frac`` (15%) of its box height, in
    which case the last frame (within ``lookback`` frames) where the bottom was at its
    running maximum. Known risk: a player running AWAY from the camera also raises his
    box bottom; over 8 frames that can exceed 15% of the box height, in which case the
    anchor lags by a few frames.
  Anchors use the RAW projected point of the chosen frame (smoothing would mix in the
  airborne neighbours); velocities and sequences use the smoothed tracks.
"""

from __future__ import annotations

import numpy as np

from vbghost.config import N_FRAMES
from vbghost.geometry.court import apply_h, world_to_canonical

LOOKBACK = 8
RISE_FRAC = 0.15


def fill_homographies(H: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (H_filled [41,3,3], source index [41]); source = -1 everywhere if no ok frame."""
    Hm = np.asarray(H, dtype=np.float64)
    okm = np.asarray(ok, dtype=bool) & np.isfinite(Hm).all(axis=(1, 2))
    if Hm.shape != (N_FRAMES, 3, 3) or okm.shape != (N_FRAMES,):
        raise ValueError(f"H must be [{N_FRAMES},3,3] and ok [{N_FRAMES}]")
    good = np.flatnonzero(okm)
    if good.size == 0:
        return np.full_like(Hm, np.nan), np.full(N_FRAMES, -1, dtype=int)
    src = good[np.argmin(np.abs(np.arange(N_FRAMES)[:, None] - good[None, :]), axis=1)]
    return Hm[src].copy(), src.astype(int)


def feet_px(boxes: np.ndarray) -> np.ndarray:
    """Bottom-centre [n, T, 2] of boxes [n, T, 4]."""
    b = np.asarray(boxes, dtype=np.float64)
    return np.stack([(b[..., 0] + b[..., 2]) / 2.0, b[..., 3]], axis=-1)


def project_frames(pts: np.ndarray, Hf: np.ndarray) -> np.ndarray:
    """Map image points [n, 41, 2] to world with the per-frame H [41, 3, 3]."""
    p = np.asarray(pts, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    for i in range(p.shape[1]):
        if np.isfinite(Hf[i]).all():
            out[:, i] = apply_h(Hf[i], p[:, i])
    return out


def smooth_tracks(xy: np.ndarray, weights: tuple[float, ...] = (1.0, 2.0, 1.0)) -> np.ndarray:
    """NaN-aware centred smoothing along axis 1 of [n, T, 2]; NaN frames stay NaN."""
    x = np.asarray(xy, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    half = len(w) // 2
    T = x.shape[1]
    num = np.zeros(x.shape)
    den = np.zeros(x.shape[:2] + (1,))
    valid = np.isfinite(x).all(axis=-1, keepdims=True)
    xz = np.where(valid, x, 0.0)
    for k, wk in enumerate(w):
        s = k - half
        lo, hi = max(0, -s), min(T, T - s)
        num[:, lo:hi] += wk * xz[:, lo + s:hi + s]
        den[:, lo:hi] += wk * valid[:, lo + s:hi + s]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(valid, out, np.nan)


def world_tracks(boxes: np.ndarray, Hf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (raw world [n,41,2], smoothed world [n,41,2]) from box bottom-centres."""
    raw = project_frames(feet_px(boxes), Hf)
    return raw, smooth_tracks(raw)


def _valid_frames(box_t: np.ndarray, lo: int, hi: int) -> np.ndarray:
    idx = np.arange(max(lo, 0), min(hi, N_FRAMES - 1) + 1)
    return idx[np.isfinite(box_t[idx]).all(axis=1)] if idx.size else idx


def takeoff_index(box_t: np.ndarray, lo: int, hi: int) -> int | None:
    """Frame in ``lo..hi`` with the lowest box bottom (max y2, latest on ties)."""
    b = np.asarray(box_t, dtype=np.float64)
    idx = _valid_frames(b, lo, hi)
    if idx.size == 0:
        return None
    y2 = b[idx, 3]
    return int(idx[np.flatnonzero(y2 == y2.max())[-1]])


def nearest_box_index(box_t: np.ndarray, i: int) -> int | None:
    idx = _valid_frames(np.asarray(box_t, dtype=np.float64), 0, N_FRAMES - 1)
    if idx.size == 0:
        return None
    return int(idx[np.argmin(np.abs(idx - i) + 1e-3 * (idx > i))])  # ties -> earlier


def ground_index(box_t: np.ndarray, i: int, lookback: int = LOOKBACK,
                 rise_frac: float = RISE_FRAC) -> int | None:
    """Frame whose box bottom is taken as the floor contact for anchor frame ``i``.

    ``i`` is first clamped to the nearest frame with a box (tracks end at index 29).
    """
    b = np.asarray(box_t, dtype=np.float64)
    j0 = nearest_box_index(b, i)
    if j0 is None:
        return None
    idx = _valid_frames(b, j0 - lookback, j0)
    y2 = b[idx, 3]
    h = b[j0, 3] - b[j0, 1]
    if y2.max() - b[j0, 3] <= rise_frac * h:
        return j0
    return int(idx[np.flatnonzero(y2 == y2.max())[-1]])


def anchor_world(box_t: np.ndarray, raw_t: np.ndarray, i: int) -> tuple[np.ndarray, int | None]:
    """Ground-corrected world position of one track at frame ``i`` (raw point of the
    :func:`ground_index` frame)."""
    j = ground_index(box_t, i)
    if j is None:
        return np.full(2, np.nan), None
    return np.asarray(raw_t[j], dtype=np.float64).copy(), j


def anchors_at(boxes: np.ndarray, raw: np.ndarray, i: int) -> np.ndarray:
    """Ground-corrected world positions [n, 2] of all tracks at frame ``i``."""
    return np.stack([anchor_world(boxes[t], raw[t], i)[0] for t in range(boxes.shape[0])]) \
        if boxes.shape[0] else np.zeros((0, 2))


def takeoff_world(box_t: np.ndarray, raw_t: np.ndarray, lo: int, hi: int
                  ) -> tuple[np.ndarray, int | None]:
    j = takeoff_index(box_t, lo, hi)
    if j is None:
        return np.full(2, np.nan), None
    return np.asarray(raw_t[j], dtype=np.float64).copy(), j


def slope(series: np.ndarray, lo: int, hi: int, min_pts: int = 3) -> np.ndarray:
    """Least-squares slope (units/frame) of ``series [T, 2]`` over frames lo..hi."""
    s = np.asarray(series, dtype=np.float64)
    idx = np.arange(max(lo, 0), min(hi, len(s) - 1) + 1)
    idx = idx[np.isfinite(s[idx]).all(axis=1)] if idx.size else idx
    if idx.size < min_pts:
        return np.full(2, np.nan)
    t = idx - idx.mean()
    return (t[:, None] * (s[idx] - s[idx].mean(axis=0))).sum(axis=0) / (t ** 2).sum()


def to_canonical(xy: np.ndarray, attack_from: str) -> np.ndarray:
    return world_to_canonical(np.asarray(xy, dtype=np.float64), attack_from)
