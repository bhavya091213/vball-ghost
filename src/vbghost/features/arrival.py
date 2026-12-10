"""Where the attacked ball arrived, in the canonical defending frame.

Built on :func:`vbghost.events.outcome.ball_post_contact` (image space). Boxes exist only
for indices 10..29, so before the call every track's last box is held constant up to
index 40 ("held boxes"); arrivals later than ``TRACK_LAST_INDEX + STALE_SLACK`` that rely
on boxes are at best ``approx``.

Decision procedure (``estimate_arrival``):
1. ``ball_post_contact`` with the defending tracks as the mask, scanning on past
   spurious ``reversal`` events (``_spurious_reversal``): an up->down image reversal
   (flight apex, lob, 1-px noise) is never an arrival, nor is a down->up reversal high
   in the air (above the lower ``LOW_BAND`` of the nearby players' boxes) that is not
   within ``TOUCH_W`` box widths of a defender. Before this, an apex 2 frames after the
   contact was "dropped to the floor" under the net and credited to a blocker by
   proximity, or to ``attacker_side``.
2. Velocity tests use the camera-stabilised ball (``arrival_motion.stabilize_ball``:
   pixels mapped into the image of frame ``c`` through the per-frame homographies), so
   a camera panning after the spike does not look like the ball slowing at the block.
   Block check: if the first hit is a blocker within ``BLOCK_WINDOW`` frames of ``c``, a
   block touch needs a *sustained* deflection (:func:`block_deflects`: each of the
   ``BLOCK_AHEAD`` = 3 per-frame velocities after the hit slower than ``BLOCK_SLOW`` x
   the mean post-contact incoming velocity, turned back towards the attackers, or
   turned by > ``BLOCK_ANGLE`` deg). Otherwise the blocker box was only flown past
   and step 1 is re-run without that blocker (``arr_block_pass``), so a ball that beat
   the block yields a back-court arrival. A block touch: ``touched`` = True, role
   ``blocker``, position = the blocker's take-off feet. A later hit on a blocker's box
   (often a stale held box) gets the ordinary pass-through test and, if it deflects,
   the blocker's current feet, without ``block_touch``.
   Every other ``near_defender`` hit gets the stricter pass-through test
   (velocities over the next ``PASS_AHEAD`` frames within ``PASS_ANGLE`` deg, speed
   ratio in [0.5, 2]); passed tracks are excluded and the
   scan repeats, so a ball flying across a player's silhouette is not a touch. A hit
   that deflects is credited to the defender whose expanded box holds the ball at the
   deflection frame (the box first entered may belong to a player in front).
3. ``near_defender`` (non-blocker) whose ball pixel is NOT in the bottom
   ``HIT_FLOOR_FRAC`` (15%) of the hit box or below: ``touched`` = True, position = the
   toucher's ground-corrected feet at the arrival frame. Quality ``good`` when the ball
   clearly deflects (pass-through test False) and the boxes are not stale, else
   ``approx``. A hit at floor level is treated as a floor arrival (step 4).
4. Otherwise inspect the ball at the arrival frame ``i`` (flight < 2 frames without a
   touch, or no ball at contact -> quality ``none``):
   - *body bounce*: a down->up ``reversal`` within ``TOUCH_W`` box widths of a defender
     with the ball above the bottom 15% of his box: ``touched`` = True (a dig just
     outside the expanded box), toucher's feet, quality ``approx``.
   - *floor*: any other down->up ``reversal`` (a bounce away from every defender), or
     the ball descending (dy >= 1 px) to at or below the feet level of the nearby
     players (min feet y over tracks whose feet x is within ``NEAR_W`` box widths of
     the ball x, minus 5% of their box height). Position = floor projection of the
     ball pixel through ``H[i]``. Quality ``good`` for a bounce whose projection lies
     inside the court +- ``COURT_MARGIN`` m, else ``approx``.
   - else *approx*: the ball pixel dropped vertically to the feet level of the
     horizontally nearest player and projected; quality ``approx``.
5. ``arr_track_role``: the toucher's role when touched; otherwise the role of the
   defending player whose anchor is within ``CREDIT_M`` m of the arrival point; a point
   with ``d < -0.3`` is ``attacker_side``; else ``none``.
6. Plausibility gate: an arrival point outside ``ARR_D_RANGE`` x ``ARR_W_RANGE``
   (canonical metres; a projection failure, e.g. a ball pixel above the horizon of a
   bad H) is dropped: ``dw`` = NaN, quality ``none``, ``out_of_bounds`` = True; the
   touch / role / floor flags are kept.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from vbghost.config import TRACK_LAST_INDEX
from vbghost.events.outcome import BallArrival, ball_post_contact, expand_box, point_box_distance
from vbghost.events.roles import Roles
from vbghost.features.arrival_motion import (  # noqa: F401  (re-exported)
    BLOCK_AHEAD, BLOCK_ANGLE, BLOCK_SLOW, PASS_AHEAD, PASS_ANGLE, block_deflects,
    deflection_frame, passes_through, stabilize_ball,
)
from vbghost.features.positions import (
    anchor_world, feet_px, nearest_box_index, takeoff_world, to_canonical,
)
from vbghost.geometry.court import apply_h, in_court

STALE_SLACK = 2
BLOCK_WINDOW = 6  # a block touch happens within this many frames of the contact
LOW_BAND = 0.5  # a down->up reversal is a floor bounce only in the lower half of players
HIT_FLOOR_FRAC = 0.15
COURT_MARGIN = 1.5
NEAR_W = 1.5
TOUCH_W = 1.0
CREDIT_M = 1.5
ARR_D_RANGE = (-10.0, 13.0)  # attacker side down to -10 (ball back over the net)
ARR_W_RANGE = (-3.0, 12.0)
QUALITIES = ("good", "approx", "none")
ROLES = ("digL", "digM", "digR", "off", "blocker", "attacker_side", "none")


@dataclass(frozen=True)
class Arrival:
    idx: int  # arrival frame index (-1 if no ball)
    reason: str  # ball_post_contact reason
    dw: np.ndarray  # [2] canonical (NaN if unknown)
    quality: str  # good | approx | none
    touched: bool
    track_index: int | None  # row of the credited track
    role: str  # one of ROLES
    floor: bool  # ball reached floor level
    block_touch: bool
    block_pass: bool
    out_of_bounds: bool = False  # arrival point dropped by the plausibility gate


def hold_last_boxes(boxes: np.ndarray) -> np.ndarray:
    """Copy of boxes [n,41,4] with each track's last box held to the end of the clip."""
    out = np.array(boxes, dtype=np.float64, copy=True)
    for t in range(out.shape[0]):
        ok = np.flatnonzero(np.isfinite(out[t]).all(axis=1))
        if ok.size:
            out[t, ok[-1] + 1:] = out[t, ok[-1]]
    return out


def role_of(k: int | None, roles: Roles) -> str:
    if k is None:
        return "none"
    if k in roles.diggers and len(roles.diggers) == 3:
        return ("digL", "digM", "digR")[roles.diggers.index(k)]
    if k in roles.blockers:
        return "blocker"
    if k in roles.defending:
        return "off"
    if k in roles.attacking:
        return "attacker_side"
    return "none"


def _boxes_near(boxes: np.ndarray, i: int) -> np.ndarray:
    out = np.full((boxes.shape[0], 4), np.nan)
    for t in range(boxes.shape[0]):
        j = nearest_box_index(boxes[t], i)
        if j is not None:
            out[t] = boxes[t, j]
    return out


def floor_level_y(pt: np.ndarray, boxes_i: np.ndarray) -> float:
    """Feet y of the nearby players (see module docstring); NaN if no boxes."""
    ok = np.isfinite(boxes_i).all(axis=1)
    if not ok.any():
        return float("nan")
    b = boxes_i[ok]
    feet = feet_px(b[:, None, :])[:, 0]
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    near = np.abs(feet[:, 0] - pt[0]) <= NEAR_W * w
    if not near.any():
        near = np.abs(feet[:, 0] - pt[0]) == np.abs(feet[:, 0] - pt[0]).min()
    return float(np.min(feet[near, 1] - 0.05 * h[near]))


def _drop_to_floor(pt: np.ndarray, boxes_i: np.ndarray) -> np.ndarray | None:
    ok = np.flatnonzero(np.isfinite(boxes_i).all(axis=1))
    if ok.size == 0 or not np.isfinite(pt).all():
        return None
    feet = feet_px(boxes_i[ok][:, None, :])[:, 0]
    k = int(np.argmin(np.abs(feet[:, 0] - pt[0])))
    return np.array([pt[0], max(pt[1], feet[k, 1])])


def _credit(dw: np.ndarray, anchors_dw: np.ndarray, roles: Roles) -> tuple[int | None, str]:
    if not np.isfinite(dw).all():
        return None, "none"
    cand = [k for k in roles.defending if np.isfinite(anchors_dw[k]).all()]
    if cand:
        dist = [float(np.linalg.norm(anchors_dw[k] - dw)) for k in cand]
        if min(dist) <= CREDIT_M:
            k = cand[int(np.argmin(dist))]
            return k, role_of(k, roles)
    return None, ("attacker_side" if dw[0] < -0.3 else "none")


def _recredit(ball, j, held, ids, dmask, k):
    """Track whose expanded box holds the ball at the deflection frame ``j`` (else ``k``)."""
    if j >= held.shape[1] or not np.isfinite(ball[j]).all():
        return k
    exp = expand_box(held[:, j], 0.25)
    inside = ((ball[j, 0] >= exp[:, 0]) & (ball[j, 0] <= exp[:, 2])
              & (ball[j, 1] >= exp[:, 1]) & (ball[j, 1] <= exp[:, 3]) & dmask)
    if not inside.any() or inside[k]:
        return k
    cand = np.flatnonzero(inside)
    return int(cand[np.argmin(point_box_distance(ball[j], held[cand, j]))])


def _hit_test(stab, c, i, k, roles) -> bool | None:
    """Pass-through result for a hit on row ``k``: True = flew past, False = deflected.

    ``stab`` is the camera-stabilised ball. Blockers hit within ``BLOCK_WINDOW`` frames
    of the contact get the sustained block test; later hits (a blocker playing the ball
    as a defender, or a stale held box) the ordinary pass-through test.
    """
    if k in roles.blockers and i - c <= BLOCK_WINDOW:
        d = block_deflects(stab, c, i)
        return None if d is None else not d
    return passes_through(stab, i)


def _spurious_reversal(b: np.ndarray, a: BallArrival, held: np.ndarray,
                       dmask: np.ndarray) -> bool:
    """True if a ``reversal`` event is not an arrival and the scan should go on.

    An up->down image reversal is the apex of the flight (a lob, a ball popped up by
    the block, or 1-px annotation noise on a flat spike), never a touch or a landing. A
    down->up reversal is kept when the ball is within ``TOUCH_W`` box widths of a
    defender (body bounce) or in the lower ``LOW_BAND`` of the nearby players' boxes
    (floor bounce); one high in the air away from everybody is noise.
    """
    i = a.index
    if i < 1 or not np.isfinite(b[[i - 1, i]]).all():
        return False
    if b[i, 1] - b[i - 1, 1] < 0:
        return True
    boxes_i = held[:, i]
    ok = np.isfinite(boxes_i).all(axis=1)
    if not ok.any():
        return False
    pt = b[i]
    w = boxes_i[:, 2] - boxes_i[:, 0]
    near_def = ok & dmask
    if near_def.any():
        d = point_box_distance(pt, boxes_i[near_def])
        if (d <= TOUCH_W * w[near_def]).any():
            return False
    feet = feet_px(boxes_i[ok][:, None, :])[:, 0]
    bx, ww = boxes_i[ok], w[ok]
    near = np.abs(feet[:, 0] - pt[0]) <= NEAR_W * ww
    if not near.any():
        return False
    band = float(np.min(bx[near, 1] + LOW_BAND * (bx[near, 3] - bx[near, 1])))
    return bool(pt[1] < band)


def _next_event(b, c, held, ids, dmask) -> BallArrival:
    """``ball_post_contact`` that scans on past spurious reversals."""
    a = ball_post_contact(b, c, held, ids, dmask)
    while a.reason == "reversal" and _spurious_reversal(b, a, held, dmask):
        a = ball_post_contact(b, a.index, held, ids, dmask, min_frames=1)
    return a


def _first_hit(ball, stab, c, held, ids, roles):
    """-> (arrival, credited row, passed rows, pass-through result of the final hit)."""
    dmask = np.zeros(len(ids), bool)
    dmask[list(roles.defending)] = True
    passed: list[int] = []
    while True:
        a = _next_event(ball, c, held, ids, dmask)
        k = _index_of(a.nearest_track, ids)
        if a.reason != "near_defender" or k is None:
            return a, k, passed, None
        through = _hit_test(stab, c, a.index, k, roles)
        if not through:
            j = deflection_frame(stab, a.index) if through is False else a.index
            k2 = _recredit(ball, j, held, ids, dmask, k)
            if k2 == k or _hit_test(stab, c, a.index, k2, roles) is not True:
                return a, k2, passed, through
            k = k2  # re-credited to a blocker the ball clearly flew past
        dmask[k] = False
        passed.append(k)


def _index_of(track_id: int | None, ids: np.ndarray) -> int | None:
    if track_id is None:
        return None
    hit = np.flatnonzero(np.asarray(ids) == track_id)
    return int(hit[0]) if hit.size else None


def _bounces(b: np.ndarray, i: int, ahead: int = 2) -> bool:
    """A down->up image reversal at one of the frames ``i .. i+ahead``."""
    for j in range(max(i, 1), min(i + ahead, len(b) - 2) + 1):
        if (np.isfinite(b[[j - 1, j, j + 1]]).all() and b[j, 1] - b[j - 1, 1] >= 1.0
                and b[j + 1, 1] - b[j, 1] <= -1.0):
            return True
    return False


def plausible_dw(dw: np.ndarray) -> bool:
    """True if a canonical point lies in ``ARR_D_RANGE`` x ``ARR_W_RANGE``."""
    d, w = float(dw[0]), float(dw[1])
    return ARR_D_RANGE[0] <= d <= ARR_D_RANGE[1] and ARR_W_RANGE[0] <= w <= ARR_W_RANGE[1]


def gate_arrival(a: Arrival) -> Arrival:
    """Copy of ``a`` with an implausible position dropped (module docstring, step 6)."""
    if not np.isfinite(a.dw).all() or plausible_dw(a.dw):
        return a
    return replace(a, dw=np.full(2, np.nan), quality="none", out_of_bounds=True)


def estimate_arrival(ball: np.ndarray, c: int, boxes: np.ndarray, track_ids: np.ndarray,
                     roles: Roles, raw_world: np.ndarray, Hf: np.ndarray,
                     attack_from: str) -> Arrival:
    """Arrival of the ball after the contact ``c`` (see module docstring)."""
    return gate_arrival(_estimate(ball, c, boxes, track_ids, roles, raw_world, Hf, attack_from))


def _estimate(ball: np.ndarray, c: int, boxes: np.ndarray, track_ids: np.ndarray,
              roles: Roles, raw_world: np.ndarray, Hf: np.ndarray, attack_from: str) -> Arrival:
    b = np.asarray(ball, dtype=np.float64)
    stab = stabilize_ball(b, Hf, c)
    a, k, passed, through = _first_hit(b, stab, c, hold_last_boxes(boxes), track_ids, roles)
    block_pass = any(p in roles.blockers for p in passed)
    none = Arrival(a.index if a.reason != "no_ball" else -1, a.reason, np.full(2, np.nan),
                   "none", False, None, "none", False, False, block_pass)
    if a.reason == "no_ball":
        return none
    i = a.index
    stale = i > TRACK_LAST_INDEX + STALE_SLACK
    anchors = np.stack([anchor_world(boxes[t], raw_world[t], i)[0]
                        for t in range(boxes.shape[0])]) if boxes.shape[0] else np.zeros((0, 2))
    anchors_dw = to_canonical(anchors, attack_from) if len(anchors) else anchors
    boxes_i = _boxes_near(boxes, i)
    pt = b[i]
    descending = bool(i >= 1 and np.isfinite(b[[i - 1, i]]).all() and b[i, 1] - b[i - 1, 1] >= 1.0)
    fl = floor_level_y(pt, boxes_i)
    if a.reason == "near_defender" and k is not None and np.isfinite(boxes_i[k]).all():
        # stricter for a hit box: the ball must be in its bottom HIT_FLOOR_FRAC or lower
        fl = boxes_i[k, 3] - HIT_FLOOR_FRAC * (boxes_i[k, 3] - boxes_i[k, 1])
    at_floor = bool(descending and np.isfinite(fl) and pt[1] >= fl)
    Hi = Hf[i]

    if a.reason == "near_defender" and k is not None and not at_floor:
        q = "good" if through is False and not stale else "approx"
        if k in roles.blockers and i - c <= BLOCK_WINDOW:
            pos, _ = takeoff_world(boxes[k], raw_world[k], c - 8, c)
            return Arrival(i, a.reason, to_canonical(pos, attack_from), q, True, k, "blocker",
                           False, True, block_pass)
        return Arrival(i, a.reason, anchors_dw[k], q, True, k, role_of(k, roles), False, False,
                       block_pass)
    if i - c < 2:
        return none
    bounce = a.reason == "reversal" and descending  # down -> up at i
    near_def = False
    if k is not None and np.isfinite(a.nearest_dist) and np.isfinite(boxes_i[k]).all():
        bw, bh = boxes_i[k, 2] - boxes_i[k, 0], boxes_i[k, 3] - boxes_i[k, 1]
        near_def = a.nearest_dist <= TOUCH_W * bw
        if bounce and near_def and pt[1] < boxes_i[k, 3] - HIT_FLOOR_FRAC * bh:
            return Arrival(i, a.reason, anchors_dw[k], "approx", True, k, role_of(k, roles),
                           False, k in roles.blockers and i - c <= BLOCK_WINDOW, block_pass)
    if (at_floor or bounce) and np.isfinite(Hi).all():
        world = apply_h(Hi, pt)
        dw = to_canonical(world, attack_from)
        kk, role = _credit(dw, anchors_dw, roles)
        plausible = bool(in_court(world, COURT_MARGIN))
        q = "good" if (bounce or _bounces(b, i)) and plausible else "approx"
        return Arrival(i, a.reason, dw, q, False, kk, role, True, False, block_pass)

    drop = _drop_to_floor(pt, boxes_i)
    if drop is None or not np.isfinite(Hi).all():
        return none
    dw = to_canonical(apply_h(Hi, drop), attack_from)
    kk, role = _credit(dw, anchors_dw, roles)
    return Arrival(i, a.reason, dw, "approx", False, kk, role, False, False, block_pass)
