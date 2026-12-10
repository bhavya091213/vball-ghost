"""Validation and headline metrics with video-clustered bootstrap intervals.

Everything here consumes cross-fitted (out-of-fold) per-row quantities produced by
``vbghost.models.pipeline``; nothing is refit here.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from vbghost.models.coverage import calibration_table
from vbghost.models.features import DIGGERS

Stat = Callable[[np.ndarray], float]


def cluster_bootstrap(stat: Stat, groups: np.ndarray, n_boot: int = 400, seed: int = 0,
                      alpha: float = 0.05) -> dict[str, float]:
    """Percentile CI of ``stat(row_index)`` resampling whole videos with replacement."""
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    est = float(stat(np.arange(len(groups))))
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq))])
        try:
            val = float(stat(idx))
        except ValueError:  # e.g. a single class in an AUC replicate
            continue
        if np.isfinite(val):
            reps.append(val)
    if len(reps) < 20:
        return {"est": est, "lo": float("nan"), "hi": float("nan"), "n_boot": len(reps)}
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"est": est, "lo": float(lo), "hi": float(hi), "n_boot": len(reps)}


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        raise ValueError("single class")
    return float(roc_auc_score(y, p))


def binary_scores(p: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> dict:
    """AUC (CI), Brier (CI), base-rate Brier, calibration table for predictions p of y."""
    m = np.isfinite(p) & np.isfinite(y)
    p, y, g = p[m], y[m].astype(float), groups[m]
    if m.sum() < 20 or len(np.unique(y)) < 2:
        return {"n": int(m.sum()), "note": "too few rows or a single class"}
    brier = cluster_bootstrap(lambda i: brier_score_loss(y[i], p[i]), g, n_boot, seed)
    brier_base = float(((y - y.mean()) ** 2).mean())
    return {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "mean_p": float(p.mean()),
        "auc": cluster_bootstrap(lambda i: _safe_auc(y[i], p[i]), g, n_boot, seed),
        "brier": brier,
        "brier_base_rate": brier_base,
        # > 0 means better than always predicting the base rate; < 0 means worse
        "brier_skill": 1.0 - brier["est"] / brier_base if brier_base > 0 else float("nan"),
        "calibration": calibration_table(p, y, n_bins=5),
    }


def tercile_rates(x: np.ndarray, y: np.ndarray) -> list[dict[str, float]]:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m].astype(float)
    if len(x) < 15:
        return []
    cuts = np.quantile(x, [1 / 3, 2 / 3])
    t = np.searchsorted(cuts, x, side="right")
    return [{"tercile": int(k), "n": int((t == k).sum()), "x_mean": float(x[t == k].mean()),
             "obs_rate": float(y[t == k].mean())} for k in range(3) if (t == k).any()]


def improvement_summary(v_ghost: np.ndarray, v_actual: np.ndarray, groups: np.ndarray,
                        n_boot: int, seed: int) -> dict:
    """Mean improvement (percentage points) and share of attacks improved by > 5 points."""
    d = 100.0 * (v_ghost - v_actual)
    m = np.isfinite(d)
    d, g = d[m], groups[m]
    if len(d) < 10:
        return {"n": int(len(d)), "note": "too few rows"}
    return {"n": int(len(d)),
            "mean_pp": cluster_bootstrap(lambda i: d[i].mean(), g, n_boot, seed),
            "share_gt_5pp": cluster_bootstrap(lambda i: (d[i] > 5.0).mean(), g, n_boot, seed),
            "median_pp": float(np.median(d))}


def role_moves(ghost: np.ndarray, actual: np.ndarray, zones: np.ndarray, groups: np.ndarray,
               n_boot: int, seed: int) -> dict:
    """Mean displacement (dd toward end line, dw toward defenders' right) per role and zone."""
    disp = ghost - actual  # [N,3,2]
    ok = np.isfinite(disp).all(axis=(1, 2))
    out: dict = {}
    for zone in ["all", *sorted(set(zones[ok].tolist()))]:
        m = ok & ((zones == zone) if zone != "all" else True)
        if m.sum() < 10:
            continue
        g = groups[m]
        entry = {"n": int(m.sum())}
        for i, k in enumerate(DIGGERS):
            dd, dw = disp[m, i, 0], disp[m, i, 1]
            entry[f"dig{k}"] = {
                "mean_dd": cluster_bootstrap(lambda j: dd[j].mean(), g, n_boot, seed),
                "mean_dw": cluster_bootstrap(lambda j: dw[j].mean(), g, n_boot, seed),
                "mean_dist": float(np.hypot(dd, dw).mean()),
            }
        dists = {k: entry[f"dig{k}"]["mean_dist"] for k in DIGGERS}
        entry["moves_most"] = f"dig{max(dists, key=dists.get)}"
        out[zone] = entry
    return out


def distance_outcome(ghost: np.ndarray, actual: np.ndarray, improvement: np.ndarray, dug: np.ndarray,
                     groups: np.ndarray, n_boot: int, seed: int) -> dict:
    """Do rows where the ghost wants big moves / big gains actually get dug less often?"""
    dist = np.hypot(*(ghost - actual).swapaxes(0, -1)).T.sum(axis=1)
    m = np.isfinite(dist) & np.isfinite(improvement) & np.isfinite(dug)
    y = dug[m].astype(float)

    def corr(x: np.ndarray) -> Stat:
        return lambda i: float(np.corrcoef(x[i], y[i])[0, 1]) if x[i].std() > 0 and y[i].std() > 0 else np.nan

    if m.sum() < 20:
        return {"n": int(m.sum()), "note": "too few rows"}
    return {"n": int(m.sum()),
            "dug_by_displacement_tercile": tercile_rates(dist[m], y),
            "dug_by_improvement_tercile": tercile_rates(improvement[m], y),
            "corr_displacement_dug": cluster_bootstrap(corr(dist[m]), groups[m], n_boot, seed),
            "corr_improvement_dug": cluster_bootstrap(corr(improvement[m]), groups[m], n_boot, seed)}
