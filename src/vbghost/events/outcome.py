"""Spike outcomes: (a) from the annotated clip sequence, (b) image-space ball arrival.

(a) ``next_clip_outcome`` / ``classify_transition`` live in
:mod:`vbghost.events.rally_outcome` (rally segmentation, winpoints, next-rally receiver)
and are re-exported here for backwards compatibility.

(b) ``ball_post_contact``: pure image space, see its docstring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vbghost.config import N_FRAMES
from vbghost.events.rally_outcome import (  # noqa: F401  (re-exports)
    DEFAULT_MAX_GAP,
    DUP_GAP,
    NEXT_RALLY_MAX_GAP,
    OUTCOME_SOURCES,
    OUTCOMES,
    RALLY_GAP,
    SPIKE_ACTIVITIES,
    classify_transition,
    next_clip_outcome,
)


@dataclass(frozen=True)
class BallArrival:
    index: int  # array index of the arrival frame
    point: np.ndarray  # [2] image px at arrival (NaN if unknown)
    nearest_track: int | None  # track id nearest to the ball at arrival
    nearest_dist: float  # px from the ball to that track's (unexpanded) box, 0 if inside
    reason: str  # 'reversal' | 'near_defender' | 'lost_visibility' | 'end_of_clip' | 'no_ball'


def expand_box(box: np.ndarray, frac: float) -> np.ndarray:
    """Expand x1 y1 x2 y2 by ``frac`` of width/height on each side."""
    b = np.asarray(box, dtype=np.float64)
    w, h = b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]
    return np.stack([b[..., 0] - frac * w, b[..., 1] - frac * h,
                     b[..., 2] + frac * w, b[..., 3] + frac * h], axis=-1)


def point_box_distance(pt: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Euclidean px distance from ``pt`` [2] to each box [m, 4] (0 inside, NaN box -> NaN)."""
    b = np.asarray(boxes, dtype=np.float64)
    dx = np.maximum(np.maximum(b[:, 0] - pt[0], 0.0), pt[0] - b[:, 2])
    dy = np.maximum(np.maximum(b[:, 1] - pt[1], 0.0), pt[1] - b[:, 3])
    return np.hypot(dx, dy)


def _boxes_at(boxes: np.ndarray, i: int) -> np.ndarray:
    """Boxes at frame ``i``; per track falls back to the nearest frame with a box."""
    out = np.full((boxes.shape[0], 4), np.nan)
    for t in range(boxes.shape[0]):
        ok = np.flatnonzero(~np.isnan(boxes[t]).any(axis=1))
        if ok.size:
            out[t] = boxes[t, ok[np.argmin(np.abs(ok - i))]]
    return out


def _nearest(pt: np.ndarray, boxes_i: np.ndarray, ids: np.ndarray,
             cand: np.ndarray) -> tuple[int | None, float]:
    if np.isnan(pt).any() or not cand.any():
        return None, float("nan")
    d = np.where(cand, point_box_distance(pt, boxes_i), np.nan)
    if np.isnan(d).all():
        return None, float("nan")
    k = int(np.nanargmin(d))
    return int(ids[k]), float(d[k])


def ball_post_contact(
    ball: np.ndarray,
    contact_index: int,
    boxes: np.ndarray,
    track_ids: np.ndarray,
    defending_mask: np.ndarray | None = None,
    expand_frac: float = 0.25,
    min_dy: float = 1.0,
    min_frames: int = 2,
) -> BallArrival:
    """First event after contact in image space.

    Scans frames ``i > contact_index + min_frames - 1`` and stops at the first of:
    - ``near_defender``: the ball lies inside an expanded (by ``expand_frac``) box of a
      defending track at frame ``i`` (boxes only exist for indices 10..29);
    - ``reversal``: the vertical direction flips, i.e. ``dy`` into ``i`` and out of ``i``
      have opposite signs and both ``|dy| >= min_dy`` px;
    - ``lost_visibility``: the ball is NaN at ``i`` (arrival = last visible frame).
    Otherwise ``end_of_clip`` at index 40. The nearest track (among defending tracks if
    a mask is given) is measured to the boxes at the arrival frame, falling back per
    track to its nearest annotated frame.
    """
    b = np.asarray(ball, dtype=np.float64)
    bx = np.asarray(boxes, dtype=np.float64)
    ids = np.asarray(track_ids)
    if b.shape != (N_FRAMES, 2):
        raise ValueError(f"ball must have shape ({N_FRAMES}, 2), got {b.shape}")
    if bx.ndim != 3 or bx.shape[1:] != (N_FRAMES, 4) or len(ids) != bx.shape[0]:
        raise ValueError("boxes must be [n, 41, 4] and match track_ids")
    if not 0 <= contact_index < N_FRAMES:
        raise ValueError(f"contact_index {contact_index} outside 0..{N_FRAMES - 1}")
    dmask = np.ones(len(ids), bool) if defending_mask is None else np.asarray(defending_mask, bool)
    if dmask.shape != (len(ids),):
        raise ValueError("defending_mask must have one entry per track")

    def finish(i: int, reason: str) -> BallArrival:
        pt = b[i].copy()
        tid, dist = _nearest(pt, _boxes_at(bx, i), ids, dmask)
        return BallArrival(i, pt, tid, dist, reason)

    if np.isnan(b[contact_index]).any():
        return BallArrival(contact_index, np.full(2, np.nan), None, float("nan"), "no_ball")
    for i in range(contact_index + 1, N_FRAMES):
        if np.isnan(b[i]).any():
            return finish(i - 1, "lost_visibility")
        if i < contact_index + min_frames:
            continue
        exp = expand_box(bx[:, i], expand_frac)
        inside = (
            (b[i, 0] >= exp[:, 0]) & (b[i, 0] <= exp[:, 2])
            & (b[i, 1] >= exp[:, 1]) & (b[i, 1] <= exp[:, 3]) & dmask
        )
        if inside.any():
            return finish(i, "near_defender")
        if i + 1 < N_FRAMES and not np.isnan(b[i + 1]).any():
            dy_in, dy_out = b[i, 1] - b[i - 1, 1], b[i + 1, 1] - b[i, 1]
            if abs(dy_in) >= min_dy and abs(dy_out) >= min_dy and np.sign(dy_in) != np.sign(dy_out):
                return finish(i, "reversal")
    return finish(N_FRAMES - 1, "end_of_clip")
