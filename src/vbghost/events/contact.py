"""Spike contact frame from the image-space ball track.

For each candidate index ``i`` in ``[center - half_window, center + half_window]`` the
incoming velocity is the mean of the last ``k`` frame-to-frame displacements ending at
``i`` and the outgoing velocity the mean of the first ``k`` starting at ``i``. The
contact is the ``i`` maximising ``|v_out - v_in|`` (velocity change), tie-broken by the
speed jump ``|v_out| - |v_in|``, among candidates whose speed jump is positive (and
change >= ``min_change``) if any exist; otherwise among all candidates. Without that
preference a block touch 1-3 frames after the spike (bigger velocity change, but the
ball slows down) was picked as the contact. Short gaps (<= ``max_gap`` frames) are linearly
interpolated first. If no candidate has both velocities, or the best change is below
``min_change`` px/frame, the method falls back to the annotated frame (index 20).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vbghost.config import MID, N_FRAMES


@dataclass(frozen=True)
class ContactEstimate:
    index: int  # array index of the contact frame (0..40)
    v_pre: np.ndarray  # [2] px/frame before contact (NaN if unknown)
    v_post: np.ndarray  # [2] px/frame after contact (NaN if unknown)
    change: float  # |v_post - v_pre| px/frame (NaN on fallback without data)
    method: str  # 'velocity_change' | 'fallback'


def interpolate_gaps(ball: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """Linearly fill interior NaN runs of length <= ``max_gap``. Returns a new array."""
    b = np.array(ball, dtype=np.float64, copy=True)
    valid = ~np.isnan(b).any(axis=1)
    idx = np.flatnonzero(valid)
    for a, c in zip(idx[:-1], idx[1:]):
        gap = c - a - 1
        if 0 < gap <= max_gap:
            t = (np.arange(a + 1, c) - a) / (c - a)
            b[a + 1 : c] = b[a] + t[:, None] * (b[c] - b[a])
    return b


def _mean_velocity(ball: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Mean displacement over frames start..stop (needs all of them valid)."""
    if start < 0 or stop >= len(ball) or stop <= start:
        return np.full(2, np.nan)
    seg = ball[start : stop + 1]
    if np.isnan(seg).any():
        return np.full(2, np.nan)
    return (seg[-1] - seg[0]) / (stop - start)


def velocities_at(ball: np.ndarray, i: int, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Incoming and outgoing mean velocities around index ``i`` (px/frame)."""
    return _mean_velocity(ball, i - k, i), _mean_velocity(ball, i, i + k)


def estimate_contact(
    ball: np.ndarray,
    center: int = MID,
    half_window: int = 6,
    k: int = 2,
    max_gap: int = 2,
    min_change: float = 2.0,
) -> ContactEstimate:
    """Estimate the spike contact index from ball [41, 2] (NaN = not visible)."""
    b = np.asarray(ball, dtype=np.float64)
    if b.shape != (N_FRAMES, 2):
        raise ValueError(f"ball must have shape ({N_FRAMES}, 2), got {b.shape}")
    filled = interpolate_gaps(b, max_gap)
    best: tuple[bool, float, float, int, np.ndarray, np.ndarray] | None = None
    lo, hi = max(k, center - half_window), min(N_FRAMES - 1 - k, center + half_window)
    for i in range(lo, hi + 1):
        v_in, v_out = velocities_at(filled, i, k)
        if np.isnan(v_in).any() or np.isnan(v_out).any():
            continue
        change = float(np.linalg.norm(v_out - v_in))
        jump = float(np.linalg.norm(v_out) - np.linalg.norm(v_in))
        # a spike speeds the ball up; a block/dig right after it can change the velocity
        # even more but slows the ball, so speed-increasing candidates win first
        key = (jump > 0 and change >= min_change, change, jump)
        if best is None or key > best[:3]:
            best = (*key, i, v_in, v_out)
    if best is None or best[1] < min_change:
        v_in, v_out = velocities_at(filled, center, k)
        change = float(np.linalg.norm(v_out - v_in))
        return ContactEstimate(center, v_in, v_out, change, "fallback")
    _, change, _, i, v_in, v_out = best
    return ContactEstimate(i, v_in, v_out, change, "velocity_change")
