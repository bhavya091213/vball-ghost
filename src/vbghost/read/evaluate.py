"""Scores with video-clustered bootstrap CIs, paired comparisons, BH correction."""

from __future__ import annotations

import numpy as np

N_BOOT = 400


def _video_index(vids: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(vids == v) for v in np.unique(vids)]


def boot_samples(vids: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> list[np.ndarray]:
    """Row index arrays of a video-clustered bootstrap (whole videos resampled)."""
    groups = _video_index(np.asarray(vids))
    rng = np.random.default_rng(seed)
    return [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            for _ in range(n_boot)]


def macro_f1(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    f1 = []
    for c in range(k):
        tp = np.sum((pred == c) & (y == c))
        fp, fn = np.sum((pred == c) & (y != c)), np.sum((pred != c) & (y == c))
        if tp + fn == 0:
            continue
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else np.nan


def _stats(P: np.ndarray, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    p, t = P[rows], y[rows]
    pred = p.argmax(1)
    return np.array([float(-np.log(p[np.arange(len(t)), t]).mean()),
                     float((pred == t).mean()), macro_f1(t, pred, P.shape[1])])


def _ci(a: np.ndarray) -> list[float]:
    return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]


def score_classes(P: np.ndarray, y: np.ndarray, boots: list[np.ndarray],
                  base: np.ndarray | None = None) -> dict:
    """log-loss / accuracy / macro-F1 with clustered CIs; if ``base`` probabilities are
    given, paired differences (model - base) with CIs and one-sided bootstrap p for
    'model is better' (lower log-loss, higher accuracy)."""
    allr = np.arange(len(y))
    est = _stats(P, y, allr)
    bs = np.array([_stats(P, y, b) for b in boots])
    out = {"n": int(len(y))}
    for j, name in enumerate(("logloss", "acc", "macro_f1")):
        out[name], out[f"{name}_ci"] = float(est[j]), _ci(bs[:, j])
    if base is not None:
        eb = _stats(base, y, allr)
        bb = np.array([_stats(base, y, b) for b in boots])
        for j, name, sign in ((0, "logloss", -1), (1, "acc", 1)):
            d = bs[:, j] - bb[:, j]
            out[f"d_{name}"] = float(est[j] - eb[j])
            out[f"d_{name}_ci"] = _ci(d)
            out[f"p_better_{name}"] = float((np.sum(sign * d <= 0) + 1) / (len(d) + 1))
    return out


def score_regression(pred: np.ndarray, y: np.ndarray, boots: list[np.ndarray]) -> dict:
    def st(r):
        e = y[r] - pred[r]
        return np.array([1 - np.sum(e ** 2) / np.sum((y[r] - y[r].mean()) ** 2),
                         np.mean(np.abs(e))])
    est = st(np.arange(len(y)))
    bs = np.array([st(b) for b in boots])
    return {"n": int(len(y)), "r2": float(est[0]), "r2_ci": _ci(bs[:, 0]),
            "mae": float(est[1]), "mae_ci": _ci(bs[:, 1])}


def score_importance(imp: np.ndarray, boots: list[np.ndarray]) -> list[dict]:
    """Mean held-out log-loss increase per family, clustered CI, one-sided p (>0)."""
    out = []
    for j in range(imp.shape[1]):
        v = imp[:, j]
        if not np.isfinite(v).any():  # family absent at this offset (e.g. ball before contact)
            out.append({"mean": np.nan, "ci": [np.nan, np.nan], "p": np.nan})
            continue
        bs = np.array([np.nanmean(v[b]) for b in boots])
        out.append({"mean": float(np.nanmean(v)), "ci": _ci(bs),
                    "p": float((np.sum(bs <= 0) + 1) / (len(bs) + 1))})
    return out


def bh(p: list[float]) -> list[float]:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    if not ok.all():  # NaN p-values (untestable) are not counted as tests
        q = np.full(len(p), np.nan)
        q[ok] = bh(p[ok].tolist())
        return q.tolist()
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()
