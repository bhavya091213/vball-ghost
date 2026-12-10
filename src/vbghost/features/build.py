"""Assemble one samples row (+ one sequences entry) per spike clip.

Every spike clip yields a row; rows that cannot be used carry ``usable=False`` and a
``;``-joined ``unusable_reason`` (no_ball_at_contact, no_tracks, no_court, court_bad
(no ok homography at all), court_not_ok_at_c (``ok[c]`` False), court_low_score
(``court_score < min_court_score``), no_attacker, roles_invalid, and the role sanity
gates digger_out_of_bounds / diggers_too_shallow).
``court_score`` is the clip's ``ref_score`` when the court npz has one, else
``score`` of the H frame used at ``c``; ``court_frame_score`` is always the latter. Positions: see ``positions``; arrival: ``arrival``; pose:
``pose_features``; dug: ``labels``. Extra columns beyond the contract:
``court_src_gap`` (|frame of the H used at c - c|), ``court_ok_frac``, ``att_idx``
(take-off frame), the ``_n`` direction-normalised attacker pose columns
(``att_shoulder_ang_n, att_hip_ang_n, att_sh_hip_twist_n, att_torso_lean_n,
att_arm_dir_n``), ``arr_floor, arr_block_touch, arr_block_pass``, ``dug_source``,
``label_conflict``, ``dig{k}_tid`` (track ids).
Sequences (offsets -10..+9 around ``c``): ``att_kpts`` x/y normalised to the attacker's
box at each frame ((x-x1)/w, (y-y1)/h) with x mirrored (1-x) for ``r_spike`` so +x
points to the defence, conf raw; ``dig_dw`` smoothed canonical tracks of digL/M/R;
``ball_px`` ball pixel / img_w (not mirrored). ``dig_dw`` points outside the
digger plausibility box (``roles.in_dig_bounds``) are NaN. ``att_arm_side`` is None
(NA) when no attacker pose is available.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vbghost.events.contact import estimate_contact, interpolate_gaps
from vbghost.events.roles import GATE_REASONS, Roles, assign_roles, in_dig_bounds
from vbghost.features import pose_features as pf
from vbghost.features.arrival import estimate_arrival
from vbghost.features.ball_features import ball_features, floor_proxy_px
from vbghost.features.labels import dug_from_outcome, dug_label
from vbghost.features.positions import (
    anchor_world, anchors_at, fill_homographies, slope, takeoff_world, to_canonical,
    world_tracks,
)
from vbghost.geometry.court import apply_h
from vbghost.io.tracks import ClipTracks

SEQ_OFFSETS = np.arange(-10, 10)
DIG_KEYS = ("L", "M", "R")
MIN_COURT_SCORE = 0.4


@dataclass(frozen=True)
class ClipInputs:
    vid: int
    clip: int
    attack_from: str  # 'left' | 'right'
    ball: np.ndarray  # [41, 2]
    tracks: ClipTracks | None
    court: dict | None  # H [41,3,3], ok [41], score [41], optional ref_score []
    pose: dict | None  # kpts [n,41,17,3], track_ids [n]
    img_w: float
    img_h: float
    next_outcome: str
    next_gap: float


def empty_sequences() -> dict:
    T = len(SEQ_OFFSETS)
    return {"att_kpts": np.full((T, 17, 3), np.nan, np.float32),
            "dig_dw": np.full((3, T, 2), np.nan, np.float32),
            "ball_px": np.full((T, 2), np.nan, np.float32)}


def _pose_lookup(pose: dict | None, tracks: ClipTracks) -> dict[int, np.ndarray]:
    """Track row -> kpts [41,17,3]."""
    if pose is None:
        return {}
    pid = {int(t): k for k, t in enumerate(np.asarray(pose["track_ids"]))}
    return {r: np.asarray(pose["kpts"][pid[int(t)]], dtype=np.float64)
            for r, t in enumerate(tracks.track_ids) if int(t) in pid}


def _prefixed(prefix: str, d: dict) -> dict:
    return {f"{prefix}{k}": v for k, v in d.items()}


def _attacker(inp: ClipInputs, c: int, k: int | None, raw, smooth, kp) -> dict:
    out = _attacker_raw(inp, c, k, raw, smooth, kp)
    return {**out, "att_arm_side": out.get("att_arm_side") or None}  # '' -> NA


def _attacker_raw(inp: ClipInputs, c: int, k: int | None, raw, smooth, kp) -> dict:
    out = _prefixed("att_", pf.empty_attacker())
    out.update(att_d=np.nan, att_w=np.nan, att_vd=np.nan, att_vw=np.nan,
               att_reach_rel=np.nan, att_idx=np.nan)
    if k is None:
        return out
    box = inp.tracks.boxes[k]
    pos, j = takeoff_world(box, raw[k], c - 8, c - 1)
    if j is not None:
        dw = to_canonical(pos, inp.attack_from)
        v = slope(to_canonical(raw[k], inp.attack_from), j - 4, j)  # raw: c+1.. is airborne
        out.update(att_d=dw[0], att_w=dw[1], att_vd=v[0], att_vw=v[1], att_idx=j)
    bc = box[c]
    ball_c = interpolate_gaps(inp.ball, 2)[c]
    if np.isfinite(bc).all() and np.isfinite(ball_c).all() and bc[3] > bc[1]:
        out["att_reach_rel"] = float((bc[3] - ball_c[1]) / (bc[3] - bc[1]))
    if k in kp and np.isfinite(kp[k][c]).any():
        out.update(_prefixed("att_", pf.attacker_pose(kp[k][c], inp.attack_from)))
    return out


def _block(inp: ClipInputs, c: int, roles: Roles, raw, att_w: float) -> dict:
    ws = []
    for k in roles.blockers:
        pos, j = takeoff_world(inp.tracks.boxes[k], raw[k], c - 8, c)
        if j is not None:
            ws.append(float(to_canonical(pos, inp.attack_from)[1]))
    if not ws:
        return dict(n_block=len(roles.blockers), block_w_min=np.nan, block_w_max=np.nan,
                    block_w_mean=np.nan, block_rel_w=np.nan, block_span=np.nan)
    mean = float(np.mean(ws))
    return dict(n_block=len(roles.blockers), block_w_min=min(ws), block_w_max=max(ws),
                block_w_mean=mean, block_rel_w=mean - att_w, block_span=max(ws) - min(ws))


def _diggers(inp: ClipInputs, c: int, roles: Roles, raw, smooth, kp) -> dict:
    out: dict = {}
    boxes = inp.tracks.boxes
    for key, k in zip(DIG_KEYS, list(roles.diggers) + [None] * 3):
        p = f"dig{key}_"
        out.update(_prefixed(p, pf.empty_digger()))
        out.update({f"{p}d": np.nan, f"{p}w": np.nan, f"{p}d_m5": np.nan,
                    f"{p}w_m5": np.nan, f"{p}speed": np.nan, f"{p}tid": -1})
        if k is None or len(roles.diggers) != 3:
            continue
        now = to_canonical(anchor_world(boxes[k], raw[k], c)[0], inp.attack_from)
        m5 = to_canonical(anchor_world(boxes[k], raw[k], c - 5)[0], inp.attack_from)
        sm = smooth[k]
        speed = (float(np.linalg.norm(sm[c] - sm[c - 3]) / 3.0)
                 if np.isfinite(sm[[c, c - 3]]).all() else np.nan)
        out.update({f"{p}d": now[0], f"{p}w": now[1], f"{p}d_m5": m5[0], f"{p}w_m5": m5[1],
                    f"{p}speed": speed, f"{p}tid": int(inp.tracks.track_ids[k])})
        if k in kp and np.isfinite(kp[k][c]).any():
            out.update(_prefixed(p, pf.digger_pose(kp[k][c])))
    return out


def _others(inp: ClipInputs, c: int, roles: Roles, anchors_dw: np.ndarray) -> dict:
    rest = sorted(roles.others, key=lambda k: anchors_dw[k, 1])[:3]
    out = {}
    for j in range(3):
        dw = anchors_dw[rest[j]] if j < len(rest) else (np.nan, np.nan)
        out[f"off{j}_d"], out[f"off{j}_w"] = float(dw[0]), float(dw[1])
    return out


def _sequences(inp: ClipInputs, c: int, roles: Roles, smooth, kp) -> dict:
    seq = empty_sequences()
    idx = c + SEQ_OFFSETS
    valid = (idx >= 0) & (idx < 41)
    vi, si = idx[valid], np.flatnonzero(valid)
    seq["ball_px"][si] = inp.ball[vi] / inp.img_w
    for n, k in enumerate(roles.diggers[:3] if len(roles.diggers) == 3 else ()):
        dw = to_canonical(smooth[k, vi], inp.attack_from)
        seq["dig_dw"][n, si] = np.where(in_dig_bounds(dw)[:, None], dw, np.nan)
    k = roles.attacker
    if k is not None and k in kp:
        box = inp.tracks.boxes[k, vi]
        kpt = kp[k][vi].copy()
        wh = np.stack([box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]], axis=-1)
        kpt[..., :2] = (kpt[..., :2] - box[:, None, :2]) / wh[:, None, :]
        if inp.attack_from == "right":
            kpt[..., 0] = 1.0 - kpt[..., 0]
        seq["att_kpts"][si] = kpt
    return seq


def _base(inp: ClipInputs) -> dict:
    return dict(vid=inp.vid, clip=inp.clip, attack_from=inp.attack_from, img_w=inp.img_w,
                img_h=inp.img_h, next_outcome=inp.next_outcome, next_gap=inp.next_gap,
                dug_strict=inp.next_outcome == "dug")


def _court_quality(court: dict, c: int, min_score: float) -> tuple[dict, np.ndarray, list[str]]:
    """-> (row fields, filled H [41,3,3], gate reasons); H is NaN if no ok frame."""
    Hf, src = fill_homographies(court["H"], court["ok"])
    ok = np.asarray(court["ok"], bool)
    frame_score = float(np.asarray(court["score"])[src[c]]) if src[c] >= 0 else np.nan
    ref = court.get("ref_score")
    score = float(ref) if ref is not None and np.isfinite(ref) else frame_score
    fields = dict(court_ok=bool(ok[c]), court_ok_frac=float(ok.mean()), court_score=score,
                  court_frame_score=frame_score,
                  court_src_gap=int(abs(src[c] - c)) if src[c] >= 0 else -1)
    if src[c] < 0:
        return fields, Hf, ["court_bad"]
    reasons = [] if ok[c] else ["court_not_ok_at_c"]
    if not (np.isfinite(score) and score >= min_score):
        reasons.append("court_low_score")
    return fields, Hf, reasons


def build_sample(inp: ClipInputs, min_court_score: float = MIN_COURT_SCORE) -> tuple[dict, dict]:
    """One samples row and its sequences entry. Never raises on missing inputs."""
    row = _base(inp)
    reasons: list[str] = []
    ct = estimate_contact(inp.ball)
    c = ct.index
    row.update(c=c, contact_method=ct.method)
    if not np.isfinite(interpolate_gaps(inp.ball, 2)[c]).all():
        reasons.append("no_ball_at_contact")
    if inp.tracks is None or inp.tracks.n_tracks == 0:
        reasons.append("no_tracks")
    if inp.court is None:
        reasons.append("no_court")
    if "no_tracks" in reasons or "no_court" in reasons:
        return _finish(row, reasons), empty_sequences()

    fields, Hf, court_reasons = _court_quality(inp.court, c, min_court_score)
    row.update(fields)
    reasons += court_reasons
    if "court_bad" in court_reasons:
        return _finish(row, reasons), empty_sequences()

    tr = inp.tracks
    raw, smooth = world_tracks(tr.boxes, Hf)
    anchors = anchors_at(tr.boxes, raw, c)
    ball_c = interpolate_gaps(inp.ball, 2)[c]
    ball_xy = apply_h(Hf[c], floor_proxy_px(ball_c, tr.boxes[:, c]))
    roles = assign_roles(anchors, inp.attack_from, tr.actions, ball_xy)
    row.update(roles_valid=roles.valid, roles_reason=roles.reason, attack_w=roles.attack_w,
               n_def=len(roles.defending), n_att=len(roles.attacking), n_off=len(roles.others))
    if roles.attacker is None:
        reasons.append("no_attacker")
    if not roles.valid:
        gates = [g for g in GATE_REASONS if g in roles.reason]
        reasons.extend(gates or ["roles_invalid"])

    kp = _pose_lookup(inp.pose, tr)
    anchors_dw = to_canonical(anchors, inp.attack_from)
    row.update(_attacker(inp, c, roles.attacker, raw, smooth, kp))
    row.update(_block(inp, c, roles, raw, row["att_w"]))
    row.update(_diggers(inp, c, roles, raw, smooth, kp))
    row.update(_others(inp, c, roles, anchors_dw))
    row.update(ball_features(inp.ball, c, inp.img_w, tr.boxes, Hf, inp.attack_from,
                             roles.attacking))
    row.update(_arrival(inp, c, roles, raw, Hf))
    return _finish(row, reasons), _sequences(inp, c, roles, smooth, kp)


def _arrival(inp: ClipInputs, c: int, roles: Roles, raw, Hf) -> dict:
    a = estimate_arrival(inp.ball, c, inp.tracks.boxes, inp.tracks.track_ids, roles, raw, Hf,
                         inp.attack_from)
    dug, src, conflict = dug_label(inp.next_outcome, a.touched, a.role, a.quality, a.floor,
                                   float(a.dw[0]), float(a.dw[1]), inp.ball, a.idx)
    return dict(arr_idx=a.idx, arr_reason=a.reason, arr_track_role=a.role,
                arr_d=float(a.dw[0]), arr_w=float(a.dw[1]), arr_quality=a.quality,
                flight_frames=(a.idx - c) if a.idx >= 0 else np.nan, touched=a.touched,
                arr_floor=a.floor, arr_block_touch=a.block_touch, arr_block_pass=a.block_pass,
                arr_oob=a.out_of_bounds,
                dug=dug, dug_source=src, label_conflict=conflict)


def _finish(row: dict, reasons: list[str]) -> dict:
    if "dug" not in row:  # early exit: only the next-clip label is available
        dug, src = dug_from_outcome(row["next_outcome"])
        row = {**row, "dug": dug, "dug_source": src, "label_conflict": False}
    return {**row, "usable": not reasons, "unusable_reason": ";".join(reasons)}
