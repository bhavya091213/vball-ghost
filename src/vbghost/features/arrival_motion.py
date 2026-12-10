"""Image-space ball motion tests used by :mod:`vbghost.features.arrival`.

All velocity tests run on a *camera-stabilised* ball track (:func:`stabilize_ball`):
broadcast cameras pan to follow the spike, which shrinks the ball's image velocity
smoothly and used to fake a "slowed down at the block" deflection. A pan/tilt/zoom
camera (pure rotation) induces an image-to-image homography that is the same for every
depth, so the per-frame court homographies map a ball pixel at frame ``j`` into the
image of the reference frame even though the ball is in the air.
"""

from __future__ import annotations

import numpy as np

from vbghost.geometry.court import apply_h

PASS_ANGLE = 30.0
PASS_AHEAD = 2
BLOCK_AHEAD = 3  # sustained: every one of these outgoing velocities must be deflected
BLOCK_ANGLE = 45.0
BLOCK_SLOW = 0.4
STAB_MAX_SHIFT = 250.0  # px; a larger correction means a bad homography -> raw pixel


def stabilize_ball(ball: np.ndarray, Hf: np.ndarray | None, ref: int) -> np.ndarray:
    """Copy of ``ball`` [41,2] mapped into the image of frame ``ref`` (camera motion
    removed) via ``inv(Hf[ref]) @ Hf[j]``. Frames without a finite homography, or whose
    correction exceeds ``STAB_MAX_SHIFT`` px, keep their raw pixel."""
    b = np.array(ball, dtype=np.float64, copy=True)
    if Hf is None or not 0 <= ref < len(Hf) or not np.isfinite(Hf[ref]).all():
        return b
    try:
        inv_ref = np.linalg.inv(Hf[ref])
    except np.linalg.LinAlgError:
        return b
    for j in range(min(len(b), len(Hf))):
        if j == ref or not (np.isfinite(b[j]).all() and np.isfinite(Hf[j]).all()):
            continue
        p = apply_h(inv_ref, apply_h(Hf[j], b[j]))
        if np.isfinite(p).all() and np.linalg.norm(p - b[j]) <= STAB_MAX_SHIFT:
            b[j] = p
    return b


def passes_through(ball: np.ndarray, i: int, ahead: int = PASS_AHEAD) -> bool | None:
    """True if the ball keeps its direction and speed through frame ``i``.

    Incoming velocity ``(b[i] - b[i-2]) / 2``; every available per-frame velocity
    ``b[j+1] - b[j]`` for ``j = i .. i+ahead-1`` must be within ``PASS_ANGLE`` deg of it
    with a speed ratio in [0.5, 2]. None if fewer than 2 outgoing velocities exist.
    """
    b = np.asarray(ball, dtype=np.float64)
    if i - 2 < 0 or not np.isfinite(b[[i - 2, i]]).all():
        return None
    v_in = (b[i] - b[i - 2]) / 2.0
    n_in = np.linalg.norm(v_in)
    outs = [b[j + 1] - b[j] for j in range(i, min(i + ahead, len(b) - 1))
            if np.isfinite(b[[j, j + 1]]).all()]
    if len(outs) < 2:
        return None
    if n_in < 1e-6:
        return False
    for v in outs:
        n = np.linalg.norm(v)
        if n < 1e-6 or not 0.5 <= n / n_in <= 2.0:
            return False
        if np.degrees(np.arccos(np.clip(v_in @ v / (n_in * n), -1, 1))) >= PASS_ANGLE:
            return False
    return True


def deflection_frame(ball: np.ndarray, i: int, ahead: int = PASS_AHEAD) -> int:
    """First frame ``j`` in ``i .. i+ahead-1`` whose outgoing velocity breaks the
    pass-through test (``i`` if none can be identified)."""
    for j in range(i, i + ahead):
        if passes_through(ball[: j + 2], i) is False:
            return j
    return i


def _deflected(v_in: np.ndarray, v: np.ndarray) -> bool:
    n_in, n = float(np.linalg.norm(v_in)), float(np.linalg.norm(v))
    if n < BLOCK_SLOW * n_in:
        return True
    if v_in[0] * v[0] < 0 and abs(v[0]) > 0.25 * n_in:
        return True
    cos = float(v_in @ v / (n_in * n))
    return bool(np.degrees(np.arccos(np.clip(cos, -1, 1))) > BLOCK_ANGLE)


def block_deflects(ball: np.ndarray, c: int, i: int, ahead: int = BLOCK_AHEAD) -> bool | None:
    """True if the ball is clearly and *durably* deflected at a blocker hit at frame ``i``.

    ``ball`` should be camera-stabilised. Incoming velocity = mean velocity over
    ``max(c, i-3) .. i`` (post-contact frames only, so a kink at ``c`` is never a
    deflection; averaging over several frames damps one-frame annotation jitter, and a
    contact estimated one frame early only lowers it, i.e. makes a touch less likely). Each of the ``ahead`` per-frame velocities
    ``b[j+1] - b[j]``, ``j = i .. i+ahead-1``, must be deflected: slower than
    ``BLOCK_SLOW`` x, turned back towards the attackers (image x reverses), or turned by
    more than ``BLOCK_ANGLE`` deg. One deviating frame (jitter) is not a touch. None
    when the incoming velocity or any of the ``ahead`` outgoing velocities is missing.
    """
    b = np.asarray(ball, dtype=np.float64)
    lo = max(c, i - 3)
    if i - lo < 1 or not np.isfinite(b[[lo, i]]).all():
        return None
    v_in = (b[i] - b[lo]) / (i - lo)
    if float(np.linalg.norm(v_in)) < 1e-6 or i + ahead >= len(b):
        return None
    outs = [b[j + 1] - b[j] for j in range(i, i + ahead)]
    if not all(np.isfinite(v).all() for v in outs):
        return None
    return all(_deflected(v_in, v) for v in outs)
