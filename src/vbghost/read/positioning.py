"""Positioning rule from the read model, evaluated cross-fitted.

For a clip in fold f the landing distribution is the cloud of labelled landing points
(depth label ``depth_d``, lateral ``pt_w``) from the OTHER folds with the same attack
zone, each point weighted by the held-out predicted probability of its depth class
(divided by the class count, so the cloud's own class mix is undone). The three diggers
are then shifted (each by at most ``radius`` m) to minimise the expected distance from
the landing point to the nearest digger. Three versions share the code: ``zone``
(uniform weights: no read at all), ``context`` and ``read`` probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vbghost.read.labels import DEPTH_CLASSES

GRID_STEP = 0.25
SWEEPS = 3
DIGGERS = ("L", "M", "R")


def _disc(radius: float) -> np.ndarray:
    g = np.arange(-radius, radius + 1e-9, GRID_STEP)
    xx, yy = np.meshgrid(g, g)
    pts = np.stack([xx.ravel(), yy.ravel()], 1)
    return pts[np.linalg.norm(pts, axis=1) <= radius + 1e-9]


def expected_gap(D: np.ndarray, cloud: np.ndarray, w: np.ndarray) -> float:
    dist = np.linalg.norm(cloud[:, None, :] - D[None, :, :], axis=-1).min(1)
    return float(np.sum(w * dist) / np.sum(w))


def optimise(D0: np.ndarray, cloud: np.ndarray, w: np.ndarray, radius: float) -> np.ndarray:
    """Coordinate descent over per-digger shifts on a disc grid (|shift| <= radius)."""
    D, cand = D0.copy(), _disc(radius)
    wn = w / np.sum(w)
    for _ in range(SWEEPS):
        for j in range(len(D)):
            others = np.delete(D, j, axis=0)
            d_oth = np.linalg.norm(cloud[:, None, :] - others[None], axis=-1).min(1)
            pos = D0[j] + cand  # [C,2]
            d_c = np.linalg.norm(cloud[None, :, :] - pos[:, None, :], axis=-1)  # [C,P]
            v = (np.minimum(d_c, d_oth[None]) * wn[None]).sum(1)
            cur = float((np.minimum(np.linalg.norm(cloud - D[j], axis=1), d_oth) * wn).sum())
            b = int(np.argmin(v))
            if v[b] < cur - 1e-9:
                D[j] = pos[b]
    return D


def zone_of(att_w: np.ndarray) -> np.ndarray:
    a = np.asarray(att_w, float)
    return np.where(a < 3, 0, np.where(a > 6, 2, 1))


def rule_positions(samples: pd.DataFrame, labels: pd.DataFrame, folds: pd.Series,
                   probs: dict[str, np.ndarray | None], radius: float) -> dict[str, np.ndarray]:
    """Shifted digger positions [n, 3, 2] per rule name; rows aligned with ``samples``.
    ``probs[name]`` is held-out depth probability [n, 3] (None = uniform/zone rule)."""
    lab = labels.reindex(samples.index)
    D0 = np.stack([samples[[f"dig{k}_d", f"dig{k}_w"]].to_numpy(float) for k in DIGGERS], 1)
    zone = zone_of(samples.att_w)
    cls = lab.depth.map({c: i for i, c in enumerate(DEPTH_CLASSES)}).to_numpy()
    pts = lab[["depth_d", "pt_w"]].to_numpy(float)
    in_cloud = np.isfinite(pts).all(1) & pd.notna(cls)
    out = {name: D0.copy() for name in probs}
    for i in range(len(samples)):
        if not np.isfinite(D0[i]).all():
            continue
        m = in_cloud & (folds.to_numpy() != folds.iloc[i]) & (zone == zone[i])
        if m.sum() < 10:
            continue
        cloud, c = pts[m], cls[m].astype(int)
        counts = np.bincount(c, minlength=len(DEPTH_CLASSES)).astype(float)
        for name, P in probs.items():
            p = np.ones(len(DEPTH_CLASSES)) if P is None else P[i]
            if not np.isfinite(p).all():
                continue
            w = p[c] / np.maximum(counts[c], 1)
            out[name][i] = optimise(D0[i], cloud, w, radius)
    return out


def nearest_gap(D: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return np.linalg.norm(D - pts[:, None, :], axis=-1).min(1)


def evaluation_points(samples: pd.DataFrame, labels: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks (aligned with samples) and points for the two evaluation sets:
    true floor landings (primary) and receiver-at-touch positions (secondary)."""
    lab = labels.reindex(samples.index)
    pt = lab[["pt_d", "pt_w"]].to_numpy(float)
    ok = np.isfinite(pt).all(1)
    floor = ok & (lab.depth_src == "floor").to_numpy()
    recv = ok & lab.role.notna().to_numpy()
    return {"floor": floor, "receiver": recv, "pts": pt}


def evaluate_rule(samples: pd.DataFrame, labels: pd.DataFrame, folds: pd.Series,
                  probs: dict[str, np.ndarray | None], radius: float,
                  boots_fn) -> tuple[dict, dict[str, np.ndarray]]:
    """Mean nearest-digger gap per rule on each evaluation set, with video-clustered
    CIs of the differences (rule - actual, read - context, read - zone)."""
    pos = rule_positions(samples, labels, folds, probs, radius)
    D0 = np.stack([samples[[f"dig{k}_d", f"dig{k}_w"]].to_numpy(float) for k in DIGGERS], 1)
    E = evaluation_points(samples, labels)
    res = {}
    for name in ("floor", "receiver"):
        m = E[name] & np.isfinite(D0).all((1, 2))
        if m.sum() < 5:
            res[name] = {"n": int(m.sum())}
            continue
        gaps = {"actual": nearest_gap(D0[m], E["pts"][m])}
        gaps.update({r: nearest_gap(P[m], E["pts"][m]) for r, P in pos.items()})
        boots = boots_fn(samples.vid.to_numpy()[m])
        out = {"n": int(m.sum()), "videos": int(samples.vid[m].nunique())}
        for r, g in gaps.items():
            out[f"gap_{r}"] = float(g.mean())
        pairs = [(r, "actual") for r in pos] + [("read", "context"), ("read", "zone")]
        for a, b in pairs:
            if a not in gaps or b not in gaps:
                continue
            d = gaps[a] - gaps[b]
            bs = np.array([d[i].mean() for i in boots])
            out[f"d_{a}_vs_{b}"] = float(d.mean())
            out[f"d_{a}_vs_{b}_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        res[name] = out
    return res, pos
