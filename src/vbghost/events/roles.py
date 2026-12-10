"""Role assignment at the contact frame from world positions.

Teams are split by court half (X < 9 left). Given the attack side:
- attacker: attacking-side track labelled ``spiking`` (nearest to the ball, else to
  the net, if several); otherwise the attacking-side track nearest the ball; without a
  ball position, the attacking-side track nearest the net;
- attack point ``w``: the attacker's canonical ``w`` (else the ball's, else unknown);
- blockers (at most ``MAX_BLOCKERS``): defending-side tracks near the net AND laterally
  near the attack point. Candidates are tracks with ``d < block_dist`` and
  ``|w - w_attack| <= BLOCK_LAT``, plus tracks labelled ``blocking`` with
  ``d < LABEL_BLOCK_DIST`` and ``|w - w_attack| <= BLOCK_LAT + LABEL_LAT_SLACK``
  (labels are for the annotated frame, positions carry ~0.3-1 m projection error).
  Labelled candidates rank first, then by ``d``; the first ``MAX_BLOCKERS`` are kept.
  Without an attack point the lateral test is skipped.
- diggers: the three defending-side non-blockers farthest from the net (largest ``d``),
  returned ordered by canonical ``w`` (left, middle, right);
- off-blockers (``others``): the remaining defending-side tracks (front-row players
  who did not block) - neither blockers nor diggers.
Roles are invalid when fewer than 3 diggers exist, a digger lies outside
``DIG_D_RANGE`` x ``DIG_W_RANGE`` (``digger_out_of_bounds``), or even the deepest
digger is within ``MIN_DEEPEST_D`` of the net (``diggers_too_shallow``: on real data
this is a court homography squashed along the court length, not a real formation;
EPFL ground truth has the deepest defender at 6.7 +- 0.75 m, min 3.3 m).
Tracks with NaN positions are ignored. Indices refer to rows of the input arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from vbghost.geometry.court import NET_X, check_side, other_side, world_to_canonical

BLOCK_DIST = 2.0  # metres from the net
LABEL_BLOCK_DIST = 3.0  # a 'blocking'-labelled track may stand this far from the net
BLOCK_LAT = 2.5  # metres in w from the attack point
LABEL_LAT_SLACK = 1.0
MAX_BLOCKERS = 3
DIG_D_RANGE = (-1.0, 13.0)
DIG_W_RANGE = (-3.0, 12.0)
MIN_DEEPEST_D = 3.0
GATE_REASONS = ("digger_out_of_bounds", "diggers_too_shallow")


@dataclass(frozen=True)
class Roles:
    attack_from: str
    attacking: tuple[int, ...]  # indices of attacking-side tracks
    defending: tuple[int, ...]  # indices of defending-side tracks
    attacker: int | None
    blockers: tuple[int, ...]
    diggers: tuple[int, ...]  # (left, middle, right) by canonical w when valid
    valid: bool
    reason: str  # 'ok' or why invalid
    others: tuple[int, ...] = ()  # off-blockers: defending, neither blocker nor digger
    attack_w: float = float("nan")  # canonical w of the attack point


def _side_indices(xy: np.ndarray, side: str) -> np.ndarray:
    ok = ~np.isnan(xy).any(axis=1)
    x = xy[:, 0]
    sel = ok & ((x < NET_X) if side == "left" else (x >= NET_X))
    return np.flatnonzero(sel)


def _pick_attacker(xy: np.ndarray, att: np.ndarray, actions: Sequence[str],
                   ball_xy: np.ndarray | None) -> int | None:
    if att.size == 0:
        return None
    spikers = np.array([i for i in att if actions[i] == "spiking"], dtype=int)
    pool = spikers if spikers.size else att
    has_ball = ball_xy is not None and not np.isnan(ball_xy).any()
    if has_ball:
        dist = np.linalg.norm(xy[pool] - ball_xy, axis=1)
    else:  # no ball: nearest the net
        dist = np.abs(xy[pool, 0] - NET_X)
    return int(pool[int(np.argmin(dist))])


def _attack_w(pos: np.ndarray, attacker: int | None, ball: np.ndarray | None,
              side: str) -> float:
    for p in (None if attacker is None else pos[attacker], ball):
        if p is not None and np.isfinite(p).all():
            return float(world_to_canonical(np.asarray(p, dtype=np.float64), side)[1])
    return float("nan")


def pick_blockers(dw: np.ndarray, labelled: np.ndarray, attack_w: float,
                  block_dist: float = BLOCK_DIST) -> np.ndarray:
    """Positions (rows of ``dw [m, 2]``) of the blockers, best first (see module doc)."""
    lat = np.abs(dw[:, 1] - attack_w) if np.isfinite(attack_w) else np.zeros(len(dw))
    by_pos = (dw[:, 0] < block_dist) & (lat <= BLOCK_LAT)
    by_label = labelled & (dw[:, 0] < LABEL_BLOCK_DIST) & (lat <= BLOCK_LAT + LABEL_LAT_SLACK)
    cand = np.flatnonzero(by_pos | by_label)
    order = np.lexsort((dw[cand, 0], ~labelled[cand]))  # labelled first, then nearest net
    return cand[order][:MAX_BLOCKERS]


def in_dig_bounds(dw: np.ndarray) -> np.ndarray:
    """[m] bool: canonical points ``dw [m, 2]`` inside the digger plausibility box."""
    return ((dw[:, 0] >= DIG_D_RANGE[0]) & (dw[:, 0] <= DIG_D_RANGE[1])
            & (dw[:, 1] >= DIG_W_RANGE[0]) & (dw[:, 1] <= DIG_W_RANGE[1]))


def assign_roles(
    xy: np.ndarray,
    attack_from: str,
    actions: Sequence[str],
    ball_xy: np.ndarray | None = None,
    block_dist: float = BLOCK_DIST,
) -> Roles:
    """Assign attacker / blockers / three diggers. ``xy`` is world [n, 2] (NaN allowed)."""
    side = check_side(attack_from)
    pos = np.asarray(xy, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError(f"xy must be [n, 2], got {pos.shape}")
    if len(actions) != pos.shape[0]:
        raise ValueError("actions must have one label per track")
    ball = None if ball_xy is None else np.asarray(ball_xy, dtype=np.float64)
    labels = [str(a).strip().lower() for a in actions]

    att = _side_indices(pos, side)
    dfd = _side_indices(pos, other_side(side))
    attacker = _pick_attacker(pos, att, labels, ball)
    attack_w = _attack_w(pos, attacker, ball, side)

    dw = world_to_canonical(pos[dfd], side) if dfd.size else np.zeros((0, 2))
    labelled = np.array([labels[i] == "blocking" for i in dfd], dtype=bool)
    is_blocker = np.zeros(dfd.size, dtype=bool)
    is_blocker[pick_blockers(dw, labelled, attack_w, block_dist)] = True
    blockers = tuple(int(i) for i in dfd[is_blocker])
    rest, rest_dw = dfd[~is_blocker], dw[~is_blocker]
    order = np.argsort(-rest_dw[:, 0], kind="stable")
    chosen, chosen_dw = rest[order[:3]], rest_dw[order[:3]]
    by_w = np.argsort(chosen_dw[:, 1], kind="stable")
    diggers = tuple(int(i) for i in chosen[by_w])
    others = tuple(int(i) for i in sorted(rest[order[3:]]))

    reasons = []
    if attacker is None:
        reasons.append("no attacking-side player")
    if len(diggers) < 3:
        reasons.append(
            f"only {len(diggers)} digger(s): {dfd.size} defending-side, {len(blockers)} blockers"
        )
    elif not in_dig_bounds(chosen_dw).all():
        reasons.append("digger_out_of_bounds")
    elif chosen_dw[:, 0].max() < MIN_DEEPEST_D:
        reasons.append("diggers_too_shallow")
    return Roles(
        attack_from=side,
        attacking=tuple(int(i) for i in att),
        defending=tuple(int(i) for i in dfd),
        attacker=attacker,
        blockers=blockers,
        diggers=diggers,
        valid=len(diggers) == 3 and not any(g in reasons for g in GATE_REASONS),
        reason="ok" if not reasons else "; ".join(reasons),
        others=others,
        attack_w=attack_w,
    )
