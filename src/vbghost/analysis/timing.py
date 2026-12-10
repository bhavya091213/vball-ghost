"""B. WHEN: how early does information about the attack's destination appear, and what
do the diggers actually do over time.

For each offset t (frames relative to contact) a ridge model sees the context features
plus ONE cue family computed only from frames <= t. Skill = per-row held-out reduction
in squared error versus the context-only model (GroupKFold by video), with a
video-clustered bootstrap CI. BH is applied across every (target, family, offset) test.
"Earliest offset" = first offset whose gain is labelled robust and stays at least
suggestive at the next offset (guards against one-frame flukes).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from vbghost.analysis import features as F
from vbghost.analysis.modeling import oof_predict, ridge
from vbghost.analysis.stats import bh_adjust, cluster_bootstrap_mean, label

OFFSETS = list(range(-10, 4))
J0 = 10  # sequence index of the contact frame
MOVE_THR = 0.05  # m/frame (~1.3-1.5 m/s at 25-30 fps) = "moving"
N_NULL = 20


def _pose_feats(kpts: np.ndarray, j: int, s: np.ndarray) -> pd.DataFrame:
    now = F.pose_from_kpts(kpts[:, j])
    prev = F.pose_from_kpts(kpts[:, max(0, j - 3)])
    out = {}
    for k, v in now.items():
        sign = s if k in ("sh_ang", "twist", "lean") else 1.0
        out[f"pose_{k}"] = sign * v
        out[f"pose_d{k}"] = sign * (v - prev[k])
    return pd.DataFrame(out)


def _ball_feats(ball: np.ndarray, j: int, s: np.ndarray, a: np.ndarray) -> pd.DataFrame:
    v = (ball[:, j] - ball[:, max(0, j - 2)]) / max(1, min(2, j))
    v5 = ball[:, j] - ball[:, max(0, j - 5)]
    return pd.DataFrame({"ball_vx_o": a * v[:, 0], "ball_vy_o": -a * s * v[:, 1],
                         "ball_dx5_o": a * v5[:, 0], "ball_dy5_o": -a * s * v5[:, 1]})


def _digger_feats(dig: np.ndarray, j: int, s: np.ndarray) -> pd.DataFrame:
    disp = dig[:, :, j] - dig[:, :, max(0, j - 5)]
    out = {}
    for i, k in enumerate("LMR"):
        out[f"dig{k}_dd"] = disp[:, i, 0]
        out[f"dig{k}_dw_o"] = s * disp[:, i, 1]
    return pd.DataFrame(out)


def family_features(seq: dict[str, np.ndarray], frame: pd.DataFrame, t: int
                    ) -> dict[str, pd.DataFrame]:
    """Cue-family feature tables using only frames <= offset t."""
    j = J0 + t
    s = frame["s"].to_numpy()
    a = np.where(frame["from_left"].to_numpy() > 0.5, 1.0, -1.0)
    fams: dict[str, pd.DataFrame] = {}
    if "att_kpts" in seq:
        fams["pose"] = _pose_feats(seq["att_kpts"], j, s)
    if "ball_px" in seq:
        fams["ball"] = _ball_feats(seq["ball_px"], j, s, a)
    if "dig_dw" in seq:
        fams["diggers"] = _digger_feats(seq["dig_dw"], j, s)
    return fams


def _aligned_frame(samples: pd.DataFrame, seq: dict[str, np.ndarray]) -> pd.DataFrame:
    return F.build_frame(samples).iloc[np.asarray(seq["row"], int)].reset_index(drop=True)


def information_curve(samples: pd.DataFrame, seq: dict[str, np.ndarray],
                      offsets: list[int] | None = None) -> dict[str, Any]:
    offsets = OFFSETS if offsets is None else offsets
    frame = _aligned_frame(samples, seq)
    g = frame["vid"].to_numpy()
    ctx, _ = F.usable_columns(frame, F.CONTEXT)
    curves: dict[str, dict[str, list[dict[str, Any]]]] = {}
    skipped: dict[str, str] = {}
    for target in F.TARGETS:
        y_all = frame[target].to_numpy(float)
        ok = np.isfinite(y_all)
        y, gg = y_all[ok], g[ok]
        base = oof_predict(ridge, frame.loc[ok, ctx].reset_index(drop=True), y, gg)
        curves[target] = {}
        for t in offsets:
            for fam, feats in family_features(seq, frame, t).items():
                keep, sk = F.usable_columns(feats[ok], list(feats.columns))
                if not keep:
                    skipped[f"{target}/{fam}/t={t}"] = "; ".join(f"{k}: {v}" for k, v in sk.items())
                    continue
                X = pd.concat([frame.loc[ok, ctx].reset_index(drop=True),
                               feats.loc[ok, keep].reset_index(drop=True)], axis=1)
                pred = oof_predict(ridge, X, y, gg)
                est = cluster_bootstrap_mean((y - base) ** 2 - (y - pred) ** 2, gg)
                d = est.as_dict()
                d.update(offset=t, r2_gain=round(est.value / float(np.var(y)), 4),
                         r2_lo=round(est.lo / float(np.var(y)), 4),
                         r2_hi=round(est.hi / float(np.var(y)), 4))
                curves[target].setdefault(fam, []).append(d)
    _label_curves(curves)
    return {"offsets": offsets, "curves": curves, "skipped": skipped,
            "earliest_offset": {t: {f: _earliest(pts) for f, pts in fams.items()}
                                for t, fams in curves.items()},
            "n_tests": sum(len(p) for fams in curves.values() for p in fams.values())}


def _label_curves(curves: dict[str, dict[str, list[dict[str, Any]]]]) -> None:
    pts = [p for fams in curves.values() for ps in fams.values() for p in ps]
    q = bh_adjust(np.array([np.nan if p["p"] is None else p["p"] for p in pts]))
    for p, qi in zip(pts, q):
        p["q_bh"] = None if not np.isfinite(qi) else round(float(qi), 5)
        lo = np.nan if p["lo"] is None else p["lo"]
        hi = np.nan if p["hi"] is None else p["hi"]
        p["label"] = label(qi, np.nan if p["p"] is None else p["p"], lo, hi)


def _earliest(points: list[dict[str, Any]]) -> int | None:
    for i, p in enumerate(points):
        nxt = points[i + 1]["label"] if i + 1 < len(points) else "robust"
        if p["label"] == "robust" and nxt in ("robust", "suggestive"):
            return int(p["offset"])
    return None


def digger_behaviour(samples: pd.DataFrame, seq: dict[str, np.ndarray],
                     seed: int = 0) -> dict[str, Any]:
    """Speed vs offset, movement onset, and direction-correctness vs a within-video null."""
    frame = _aligned_frame(samples, seq)
    dig = np.asarray(seq["dig_dw"], float)  # [N, 3, 20, 2] (d, w)
    g = frame["vid"].to_numpy()
    n, _, T, _ = dig.shape
    speed = np.linalg.norm(np.diff(dig, axis=2), axis=-1)  # [N, 3, T-1], frame j-1 -> j
    rows_speed = []
    for j in range(1, T):
        v = np.nanmean(speed[:, :, j - 1], axis=1)
        rows_speed.append({"offset": j - J0, **cluster_bootstrap_mean(v, g, one_sided=False).as_dict()})
    moving = speed > MOVE_THR
    sustained = moving[:, :, :-1] & moving[:, :, 1:]
    first = np.where(sustained.any(-1), sustained.argmax(-1) + 1 - J0, np.nan)
    onset = first[np.isfinite(first)]
    arr = frame[["arr_d", "arr_w"]].to_numpy(float)
    null_arr = _within_video_shuffles(arr, g, seed)
    direction = []
    for j in range(2, T):
        step = dig[:, :, j] - dig[:, :, j - 2]
        mover = np.linalg.norm(step, axis=-1) / 2 > MOVE_THR
        corr = _towards(dig[:, :, j - 2], step, arr)
        nul = np.nanmean([_towards(dig[:, :, j - 2], step, na) for na in null_arr], axis=0)
        diff = np.where(mover, corr - nul, np.nan)
        est = cluster_bootstrap_mean(diff.reshape(-1), np.repeat(g, 3))
        direction.append({"offset": j - J0, "n_movers": int(np.sum(mover & np.isfinite(corr))),
                          "correct_rate": _r(_nanmean(np.where(mover, corr, np.nan))),
                          "null_rate": _r(_nanmean(np.where(mover, nul, np.nan))),
                          "excess": est.as_dict()})
    q = bh_adjust(np.array([np.nan if d["excess"]["p"] is None else d["excess"]["p"]
                            for d in direction]))
    for d, qi in zip(direction, q):
        e = d["excess"]
        d["label"] = label(qi, np.nan if e["p"] is None else e["p"],
                           np.nan if e["lo"] is None else e["lo"],
                           np.nan if e["hi"] is None else e["hi"])
    return {"move_threshold_m_per_frame": MOVE_THR, "speed_by_offset": rows_speed,
            "onset": {"n_diggers": int(n * 3), "n_moved": int(len(onset)),
                      "median_offset": _r(np.median(onset)) if len(onset) else None,
                      "quartiles": [_r(x) for x in np.percentile(onset, [25, 75])] if len(onset) else None,
                      "share_by_offset": {int(o): _r(float(np.mean(onset == o))) for o in
                                          np.unique(onset)}},
            "direction": direction,
            "first_correct_offset": next((d["offset"] for d in direction
                                          if d["label"] == "robust"), None)}


def _towards(pos: np.ndarray, step: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """1.0 when the movement step points towards the arrival point (cos > 0)."""
    to = arr[:, None, :] - pos
    dot = np.sum(step * to, -1)
    out = (dot > 0).astype(float)
    return np.where(np.isfinite(dot), out, np.nan)


def _within_video_shuffles(arr: np.ndarray, g: np.ndarray, seed: int) -> list[np.ndarray]:
    """Arrival points of OTHER rallies from the same video: a chance baseline that keeps
    each team's typical positions and movement habits."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(N_NULL):
        shuffled = arr.copy()
        for v in np.unique(g):
            idx = np.flatnonzero(g == v)
            shuffled[idx] = arr[rng.permutation(idx)]
        out.append(shuffled)
    return out


def _r(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def _nanmean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def run_timing(samples: pd.DataFrame, seq: dict[str, np.ndarray],
               offsets: list[int] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"information": information_curve(samples, seq, offsets)}
    if "dig_dw" in seq:
        out["diggers"] = digger_behaviour(samples, seq)
    else:
        out["diggers"] = {"skipped": "dig_dw missing from sequences"}
    return out
