"""Shared statistics: grouped CV, clustered bootstrap, Benjamini-Hochberg, labels.

Everything that produces a number with uncertainty resamples whole videos, because
rows from one video share camera, court calibration, teams and tracking errors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

N_BOOT = 1000
ALPHA = 0.05
SUGGESTIVE_P = 0.10


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a clustered-bootstrap CI and a one-sided/two-sided p."""

    value: float
    lo: float
    hi: float
    p: float
    n: int
    n_vid: int

    def as_dict(self) -> dict[str, float | int]:
        return {"value": _r(self.value), "lo": _r(self.lo), "hi": _r(self.hi),
                "p": _r(self.p, 5), "n": self.n, "n_vid": self.n_vid}


def _r(x: float, nd: int = 4) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def group_folds(groups: np.ndarray, n_splits: int = 5) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold by video; shrinks the number of folds when there are few videos."""
    n_groups = len(np.unique(groups))
    k = max(2, min(n_splits, n_groups))
    dummy = np.zeros(len(groups))
    yield from GroupKFold(n_splits=k).split(dummy, dummy, groups)


def _cluster_index(groups: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    uniq, inv = np.unique(groups, return_inverse=True)
    return uniq, [np.flatnonzero(inv == i) for i in range(len(uniq))]


def cluster_bootstrap_mean(values: np.ndarray, groups: np.ndarray, n_boot: int = N_BOOT,
                           seed: int = 0, one_sided: bool = True) -> Estimate:
    """Mean of per-row values with a video-clustered percentile CI.

    p is the bootstrap probability that the mean is <= 0 (one-sided, "is it positive?")
    or twice the smaller tail (two-sided).
    """
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    v, g = v[ok], np.asarray(groups)[ok]
    if len(v) < 5:
        return Estimate(np.nan, np.nan, np.nan, np.nan, int(len(v)), 0)
    uniq, idx = _cluster_index(g)
    sums = np.array([v[i].sum() for i in idx])
    cnts = np.array([len(i) for i in idx], float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draw].sum(1) / np.maximum(cnts[draw].sum(1), 1)
    return Estimate(float(v.mean()), *np.percentile(boot, [2.5, 97.5]),
                    _boot_p(boot, one_sided), int(len(v)), int(len(uniq)))


def _boot_p(boot: np.ndarray, one_sided: bool) -> float:
    lower = (np.sum(boot <= 0) + 1) / (len(boot) + 1)
    if one_sided:
        return float(lower)
    upper = (np.sum(boot >= 0) + 1) / (len(boot) + 1)
    return float(min(1.0, 2 * min(lower, upper)))


def cluster_bootstrap_stat(df: pd.DataFrame, groups: np.ndarray,
                           stat: Callable[[pd.DataFrame], np.ndarray],
                           n_boot: int = 200, seed: int = 0) -> np.ndarray:
    """Re-run `stat` (returning a 1-D vector) on video-resampled copies of `df`.

    Returns an array [n_boot, k]; failed replicates are NaN rows.
    """
    uniq, idx = _cluster_index(np.asarray(groups))
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    k = len(stat(df))
    for _ in range(n_boot):
        pick = np.concatenate([idx[j] for j in rng.integers(0, len(uniq), len(uniq))])
        try:
            out.append(np.asarray(stat(df.iloc[pick]), float))
        except (ValueError, np.linalg.LinAlgError):
            out.append(np.full(k, np.nan))
    return np.vstack(out)


def summarise_boot(point: np.ndarray, boot: np.ndarray, n: int, n_vid: int) -> list[Estimate]:
    """Percentile CI + two-sided bootstrap p for each column of `boot`."""
    res = []
    for j, val in enumerate(point):
        b = boot[:, j][np.isfinite(boot[:, j])]
        if len(b) < 20:
            res.append(Estimate(float(val), np.nan, np.nan, np.nan, n, n_vid))
            continue
        lo, hi = np.percentile(b, [2.5, 97.5])
        se = float(np.std(b, ddof=1))
        # normal-approximation p from the clustered-bootstrap SE: smoother than a
        # percentile p (which is floored at 1/(B+1)) and therefore BH-friendly
        p = float(2 * norm.sf(abs(val) / se)) if se > 0 else float("nan")
        res.append(Estimate(float(val), float(lo), float(hi), p, n, n_vid))
    return res


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaN-safe)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def label(q: float, p: float, lo: float, hi: float) -> str:
    """robust: BH q < 0.05 and CI excludes 0; suggestive: raw p < 0.10; else none."""
    if not np.isfinite(p):
        return "none"
    excludes = np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)
    if np.isfinite(q) and q < ALPHA and excludes:
        return "robust"
    if p < SUGGESTIVE_P:
        return "suggestive"
    return "none"


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss = float(np.sum((y - y.mean()) ** 2))
    return float(1 - np.sum((y - pred) ** 2) / ss) if ss > 0 else float("nan")
