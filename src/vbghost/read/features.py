"""Causal feature rows at time offset ``k`` (frames relative to contact ``c``).

A feature row at offset ``k`` reads only frames ``<= c + k`` of the per-frame series
(:class:`vbghost.read.kinematics.ClipSeries`). Context columns (attacker take-off spot
and approach, block count/geometry) are measured around take-off / contact and are
treated as known at every offset: this favours the *baseline*, so any cue that beats
it does so against a conservative bar. Lengths are in attacker torso lengths (scale
estimated from frames ``<= c + k`` only), image x is mirrored so +x = towards defence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vbghost.read.kinematics import ClipSeries, joint, mid, stabilise_upto
from vbghost.read.labels import toward_cross_sign

OFFSETS = tuple(range(-8, 5))
ZONE = ["zone_l", "zone_m", "zone_r"]
CONTEXT = ZONE + ["att_d", "att_w", "att_vd", "att_vw", "n_block", "block_rel_cross",
                  "block_span"]
SET = ["set_speed", "set_angle", "set_tempo", "set_dx", "ball_rel_sh_x", "ball_rel_sh_y"]
POSE = ["wr_speed", "wr_vx", "wr_vy", "el_ang", "el_rate", "swing_ang", "swing_rate", "sh_w",
        "sh_w_rate", "hip_w", "hip_w_rate", "head_dx", "lean", "lean_rate", "jump_h", "jump_v"]
BALL = ["post_vx", "post_vy", "post_speed", "post_heading"]
DIGGERS = [f"dig{k}_{q}" for k in "LMR" for q in ("vd", "vw", "disp_d", "disp_w")]
FAMILIES = {"context": CONTEXT, "set": SET, "pose": POSE, "ball": BALL, "diggers": DIGGERS}
FEATURE_SETS = {
    "prior": [], "zone": ZONE, "context": CONTEXT, "ctx+set": CONTEXT + SET,
    "ctx+pose": CONTEXT + POSE, "ctx+ball": CONTEXT + BALL,
    "all": CONTEXT + SET + POSE + BALL, "diggers": CONTEXT + DIGGERS,
}


def _window(x: np.ndarray, now: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    lo = max(0, now - n + 1)
    t = np.arange(lo, now + 1)
    return t, x[lo: now + 1]


def _slope(x: np.ndarray, now: int, n: int = 4) -> float:
    """Least-squares slope per frame over frames ``now-n+1..now`` (finite points)."""
    t, v = _window(x, now, n)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.nan
    return float(np.polyfit(t[ok], v[ok], 1)[0])


def _last(x: np.ndarray, now: int, n: int = 3) -> float:
    _, v = _window(x, now, n)
    v = v[np.isfinite(v)]
    return float(v[-1]) if len(v) else np.nan


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def torso_scale(kp: np.ndarray, now: int) -> float:
    t = np.linalg.norm(mid(kp, "lsh", "rsh") - mid(kp, "lhip", "rhip"), axis=-1)[: now + 1]
    t = t[np.isfinite(t) & (t > 1)]
    return float(np.median(t)) if len(t) else np.nan


def pose_features(kp: np.ndarray, now: int, scale: float) -> dict:
    kp = kp[: now + 1]
    sh, hip = mid(kp, "lsh", "rsh"), mid(kp, "lhip", "rhip")
    wy = {s: _last(joint(kp, f"{s}wr")[:, 1] - sh[:, 1], now) for s in "lr"}
    side = "l" if not np.isfinite(wy["r"]) or (np.isfinite(wy["l"]) and wy["l"] < wy["r"]) else "r"
    wr, el, s_ = joint(kp, f"{side}wr"), joint(kp, f"{side}el"), joint(kp, f"{side}sh")
    rel = (wr - sh) / scale
    vx, vy = _slope(rel[:, 0], now, 3), _slope(rel[:, 1], now, 3)
    el_ang = _angle(s_, el, wr)
    swing = np.degrees(np.arctan2(-(wr - s_)[:, 1], (wr - s_)[:, 0]))
    sh_w = np.linalg.norm(joint(kp, "lsh") - joint(kp, "rsh"), axis=-1) / scale
    hip_w = np.linalg.norm(joint(kp, "lhip") - joint(kp, "rhip"), axis=-1) / scale
    head = (joint(kp, "nose")[:, 0] - mid(kp, "lear", "rear")[:, 0]) / scale
    tv = sh - hip
    lean = np.degrees(np.arctan2(tv[:, 0], -tv[:, 1]))
    hy = hip[:, 1] / scale
    low = np.nanmax(hy) if np.isfinite(hy).any() else np.nan
    return dict(wr_speed=float(np.hypot(vx, vy)), wr_vx=vx, wr_vy=vy,
                el_ang=_last(el_ang, now), el_rate=_slope(el_ang, now, 3),
                swing_ang=_last(swing, now), swing_rate=_slope(swing, now, 3),
                sh_w=_last(sh_w, now), sh_w_rate=_slope(sh_w, now),
                hip_w=_last(hip_w, now), hip_w_rate=_slope(hip_w, now),
                head_dx=_last(head, now), lean=_last(lean, now), lean_rate=_slope(lean, now),
                jump_h=float(low - _last(hy, now)), jump_v=-_slope(hy, now, 3))


def set_features(s: ClipSeries, now: int, scale: float) -> dict:
    e = min(now, s.c - 1)
    if e < 1:
        return {k: np.nan for k in SET}
    b = stabilise_upto(s.ball, s.H, e)
    x, y = b[:, 0] * s.mirror, b[:, 1]
    vx, vy = _slope(x, e, 4) / scale, _slope(y, e, 4) / scale
    apex = int(np.nanargmin(y)) if np.isfinite(y).any() else None
    sh = mid(s.kp, "lsh", "rsh")[e]
    raw = s.ball[e] * np.array([s.mirror, 1.0])
    return dict(set_speed=float(np.hypot(vx, vy)), set_angle=float(np.degrees(np.arctan2(-vy, vx))),
                set_tempo=float(e - apex) if apex is not None else np.nan,
                set_dx=float((_last(x, e) - x[apex]) / scale) if apex is not None else np.nan,
                ball_rel_sh_x=float((raw[0] - sh[0]) / scale), ball_rel_sh_y=float((raw[1] - sh[1]) / scale))


def ball_after(s: ClipSeries, now: int, scale: float) -> dict:
    if now <= s.c:
        return {k: np.nan for k in BALL}
    b = stabilise_upto(s.ball, s.H, now)
    x, y = b[:, 0] * s.mirror / scale, b[:, 1] / scale
    t = np.arange(s.c, now + 1)
    ok = np.isfinite(x[t]) & np.isfinite(y[t])
    if ok.sum() < 2:
        return {k: np.nan for k in BALL}
    vx = float(np.polyfit(t[ok], x[t][ok], 1)[0])
    vy = float(np.polyfit(t[ok], y[t][ok], 1)[0])
    return dict(post_vx=vx, post_vy=vy, post_speed=float(np.hypot(vx, vy)),
                post_heading=float(np.degrees(np.arctan2(-vy, vx))))


def digger_features(dig: np.ndarray, k: int) -> dict:
    s_now = k + 10
    out = {}
    for j, name in enumerate("LMR"):
        tr = dig[j, : s_now + 1]
        v = [_slope(tr[:, a], s_now, 3) for a in (0, 1)]
        fin = np.flatnonzero(np.isfinite(tr).all(1))
        disp = tr[fin[-1]] - tr[fin[0]] if len(fin) >= 2 else (np.nan, np.nan)
        out.update({f"dig{name}_vd": v[0], f"dig{name}_vw": v[1],
                    f"dig{name}_disp_d": float(disp[0]), f"dig{name}_disp_w": float(disp[1])})
    return out


def context_features(r: pd.Series) -> dict:
    w = float(r.att_w)
    return dict(zone_l=float(w < 3), zone_m=float(3 <= w <= 6), zone_r=float(w > 6),
                att_d=float(r.att_d), att_w=w, att_vd=float(r.att_vd), att_vw=float(r.att_vw),
                n_block=float(r.n_block),
                block_rel_cross=float(toward_cross_sign(w) * r.block_rel_w),
                block_span=float(r.block_span))


def clip_features(s: ClipSeries, ctx: pd.Series, k: int) -> dict:
    """All feature families for one clip at offset ``k`` (frames ``<= c + k`` only)."""
    now = s.c + k
    if not 0 <= now < len(s.ball):
        raise ValueError(f"offset {k} outside the clip (c={s.c})")
    scale = torso_scale(s.kp, now)
    sc = scale if np.isfinite(scale) else np.nan
    with np.errstate(all="ignore"):
        feats = {**context_features(ctx), **pose_features(s.kp, now, sc),
                 **set_features(s, now, sc), **ball_after(s, now, sc), **digger_features(s.dig, k)}
    return feats


def feature_matrix(series: dict, samples: pd.DataFrame, k: int) -> pd.DataFrame:
    rows = {i: clip_features(series[(int(r.vid), int(r["clip"]))], r, k) for i, r in samples.iterrows()}
    return pd.DataFrame.from_dict(rows, orient="index")


def post_speed_label(s: ClipSeries, ahead: int = 3) -> float:
    """Stabilised image speed of the ball over ``c..c+ahead`` in torso lengths/frame."""
    now = min(s.c + ahead, len(s.ball) - 1)
    return ball_after(s, now, torso_scale(s.kp, s.c))["post_speed"]
