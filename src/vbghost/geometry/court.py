"""Court constants, homography application and the canonical defending frame.

World frame (contract): ``X`` 0..18 along the court, ``X=0`` = end line of the team on
the LEFT of the image, net at ``X=9``; ``Y`` 0..9 across, ``Y=0`` = sideline nearest the
camera. Seen from above with the camera at the bottom, X points right and Y points
away from the camera (a right-handed frame).

Canonical defending frame ``(d, w)``:
- ``d`` = distance from the net into the defending half (0 at net, 9 at end line);
- ``w`` = lateral position from the defending team's LEFT sideline when facing the net.

Attack from the left (``attack_from="left"``, e.g. ``l_spike``), defenders on X in
[9, 18] facing -X; their left hand points to -Y, i.e. to the near (camera) sideline:
    d = X - 9,   w = Y          inverse: X = 9 + d, Y = w
Attack from the right (``r_spike``), defenders on X in [0, 9] facing +X; their left is
the far sideline Y = 9:
    d = 9 - X,   w = 9 - Y      inverse: X = 9 - d, Y = 9 - w
Both maps have linear part +I or -I (det = +1): proper rotations, never mirrors, and
the (d, w) frame keeps the world's handedness, so left stays left for the defenders.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

COURT_LENGTH = 18.0
COURT_WIDTH = 9.0
NET_X = 9.0
HALF_LENGTH = 9.0
ATTACK_LINE_DIST = 3.0  # from the net
ATTACK_LINE_X = (NET_X - ATTACK_LINE_DIST, NET_X + ATTACK_LINE_DIST)  # 6.0, 12.0
NET_HEIGHT_MEN = 2.43
NET_HEIGHT_WOMEN = 2.24

Side = Literal["left", "right"]


def check_side(side: str) -> Side:
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    return side  # type: ignore[return-value]


def other_side(side: str) -> Side:
    return "right" if check_side(side) == "left" else "left"


def attack_side_from_activity(group_activity: str) -> Side:
    """``l_spike``/``l-spike`` -> 'left', ``r_spike`` -> 'right'."""
    label = group_activity.strip().lower()
    if label[:1] == "l":
        return "left"
    if label[:1] == "r":
        return "right"
    raise ValueError(f"Cannot infer side from group activity {group_activity!r}")


def _as_points(pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[-1] != 2:
        raise ValueError(f"points must have last dimension 2, got shape {arr.shape}")
    return arr


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply homography ``H`` (3x3) to points ``[..., 2]``; NaN in -> NaN out.

    Points mapping to (near) infinity (|w| < 1e-12) become NaN.
    """
    Hm = np.asarray(H, dtype=np.float64)
    if Hm.shape != (3, 3):
        raise ValueError(f"H must be 3x3, got {Hm.shape}")
    p = _as_points(pts)
    homog = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], axis=-1)
    out = homog @ Hm.T
    w = out[..., 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        res = out[..., :2] / w
    return np.where(np.abs(w) < 1e-12, np.nan, res)


def world_to_canonical(xy: np.ndarray, attack_from: str) -> np.ndarray:
    """World ``(X, Y)`` -> canonical defending ``(d, w)`` (see module docstring)."""
    p = _as_points(xy)
    if check_side(attack_from) == "left":
        return np.stack([p[..., 0] - NET_X, p[..., 1]], axis=-1)
    return np.stack([NET_X - p[..., 0], COURT_WIDTH - p[..., 1]], axis=-1)


def canonical_to_world(dw: np.ndarray, attack_from: str) -> np.ndarray:
    """Inverse of :func:`world_to_canonical`."""
    p = _as_points(dw)
    if check_side(attack_from) == "left":
        return np.stack([NET_X + p[..., 0], p[..., 1]], axis=-1)
    return np.stack([NET_X - p[..., 0], COURT_WIDTH - p[..., 1]], axis=-1)


def canonical_affine(attack_from: str) -> np.ndarray:
    """3x3 matrix A with ``(d, w, 1) = A @ (X, Y, 1)``."""
    if check_side(attack_from) == "left":
        return np.array([[1.0, 0, -NET_X], [0, 1.0, 0], [0, 0, 1.0]])
    return np.array([[-1.0, 0, NET_X], [0, -1.0, COURT_WIDTH], [0, 0, 1.0]])


def side_of(xy: np.ndarray) -> np.ndarray:
    """Object array of 'left'/'right'/'' (NaN) per point, split at the net X=9."""
    p = _as_points(xy)
    x = p[..., 0]
    out = np.full(x.shape, "", dtype=object)
    out[x < NET_X] = "left"
    out[x >= NET_X] = "right"
    return out


def in_court(xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """True where the point lies within the court expanded by ``margin`` metres."""
    p = _as_points(xy)
    x, y = p[..., 0], p[..., 1]
    with np.errstate(invalid="ignore"):
        return (
            (x >= -margin) & (x <= COURT_LENGTH + margin)
            & (y >= -margin) & (y <= COURT_WIDTH + margin)
        )


def in_half(xy: np.ndarray, side: str, margin: float = 0.0) -> np.ndarray:
    """True where the point lies in the given half (net line inclusive) +- margin.

    The margin extends the half outwards (end line and sidelines) but never across
    the net.
    """
    p = _as_points(xy)
    x = p[..., 0]
    inside = in_court(p, margin)
    with np.errstate(invalid="ignore"):
        if check_side(side) == "left":
            return inside & (x <= NET_X)
        return inside & (x >= NET_X)
