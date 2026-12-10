"""Checks on the ghost gain beyond the model-internal score.

* realised-arrival scoring: P(dug) at the OBSERVED arrival point under the scorer kernel,
  for actual vs ghost positions, on all in-court arrivals and on the subset whose arrival
  label is NOT a defender's feet (floor landings / untracked balls). For touched balls the
  arrival label is the toucher's feet, which biases the all-rows check toward actual.
* ghost minus imitation, shrinkage toward role means, share of moves at the radius cap,
* cross-fold recalibration of the value model (isotonic and Platt).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

from vbghost.models import evaluate as ev
from vbghost.models.features import DIGGERS

DEFENDER_ROLES = ("digL", "digM", "digR", "off")
INDEPENDENT_DEF = ("arrival label not tied to a defender's feet: arr_floor is True or "
                   "arr_track_role not in digL/digM/digR/off")


def independent_arrivals(df: pd.DataFrame) -> np.ndarray:
    """Bool [N]: arrival label is a floor landing or not attached to a defender track."""
    n = len(df)
    floor = (df["arr_floor"].astype("boolean").fillna(False).to_numpy(dtype=bool)
             if "arr_floor" in df.columns else np.zeros(n, dtype=bool))
    role = (df["arr_track_role"].astype("string").fillna("none")
            if "arr_track_role" in df.columns else pd.Series(["none"] * n, index=df.index))
    return floor | ~role.isin(DEFENDER_ROLES).to_numpy(dtype=bool)


def _mean_pp(summary: dict) -> float:
    return float(summary["mean_pp"]["est"]) if "mean_pp" in summary else float("nan")


def summarise(df: pd.DataFrame, cols: dict, radii: tuple[float, ...], n_boot: int, seed: int) -> dict:
    """Per radius: honest model-internal gain, ghost minus imitation, realised-arrival gains."""
    vids = df["vid"].to_numpy()
    indep = independent_arrivals(df)
    a = cols["P_real_actual"]
    out: dict = {}
    for r in radii:
        g = cols[f"P_real_ghost_{r}"]
        e = {"honest": ev.improvement_summary(cols[f"V_ghost_{r}"], cols["V_actual_score"], vids, n_boot, seed),
             "realised_all": ev.improvement_summary(g, a, vids, n_boot, seed),
             "realised_independent": ev.improvement_summary(np.where(indep, g, np.nan), a, vids, n_boot, seed)}
        if "V_imitation" in cols:
            e["ghost_minus_imitation"] = ev.improvement_summary(
                cols[f"V_ghost_{r}"], cols["V_imitation"], vids, n_boot, seed)
        out[str(r)] = e
    return out


def realised_check(df: pd.DataFrame, cols: dict, radii: tuple[float, ...], n_boot: int, seed: int) -> dict:
    vids = df["vid"].to_numpy()
    indep = independent_arrivals(df)
    base = np.isfinite(cols["P_real_actual"])
    out: dict = {"definition_independent": INDEPENDENT_DEF, "scorer": "half-2 kernel + flight model (out of fold)",
                 "n_all": int(base.sum()), "n_all_videos": int(len(np.unique(vids[base]))),
                 "n_independent": int((base & indep).sum()),
                 "n_independent_videos": int(len(np.unique(vids[base & indep]))), "by_R": {}}
    a = cols["P_real_actual"]
    for r in radii:
        g = cols[f"P_real_ghost_{r}"]
        e = {"all": ev.improvement_summary(g, a, vids, n_boot, seed),
             "independent": ev.improvement_summary(np.where(indep, g, np.nan), a, vids, n_boot, seed)}
        out["by_R"][str(r)] = e
    if "P_real_imitation" in cols:
        im = cols["P_real_imitation"]
        out["imitation"] = {"all": ev.improvement_summary(im, a, vids, n_boot, seed),
                            "independent": ev.improvement_summary(np.where(indep, im, np.nan), a, vids, n_boot, seed)}
    return out


def ghost_minus_imitation(df: pd.DataFrame, cols: dict, radii: tuple[float, ...], n_boot: int, seed: int) -> dict:
    vids = df["vid"].to_numpy()
    imit = ev.improvement_summary(cols["V_imitation"], cols["V_actual_score"], vids, n_boot, seed)
    out: dict = {}
    for r in radii:
        gm = ev.improvement_summary(cols[f"V_ghost_{r}"], cols["V_imitation"], vids, n_boot, seed)
        ghost = _mean_pp(ev.improvement_summary(cols[f"V_ghost_{r}"], cols["V_actual_score"], vids, 0, seed))
        out[str(r)] = gm | {"imitation_share_of_gain": _mean_pp(imit) / ghost if ghost else float("nan")}
    return out


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 2 and x[m].std() > 0 and y[m].std() > 0 else float("nan")


def shrinkage(cols: dict, actual: np.ndarray, role_mean: np.ndarray, radii: tuple[float, ...]) -> dict:
    """Correlation of ghost displacement with (cross-fitted role mean - actual), per R."""
    target = role_mean - actual
    out: dict = {"target": "out-of-fold role-mean position minus actual"}
    for r in radii:
        disp = cols[f"ghost_{r}"] - actual
        entry = {"pooled": _corr(disp.ravel(), target.ravel())}
        for i, k in enumerate(DIGGERS):
            entry[f"dig{k}"] = _corr(disp[:, i].ravel(), target[:, i].ravel())
        out[str(r)] = entry
    return out


def radius_cap(cols: dict, actual: np.ndarray, radii: tuple[float, ...], tol: float = 0.02) -> dict:
    """Share of digger moves that end on the radius cap (|move| >= R - tol) or do not move."""
    out: dict = {}
    for r in radii:
        dist = np.linalg.norm(cols[f"ghost_{r}"] - actual, axis=-1)  # [N,3]
        ok = np.isfinite(dist)
        d = dist[ok]
        out[str(r)] = {"n_moves": int(ok.sum()), "share_at_cap": float((d >= r - tol).mean()),
                       "share_unmoved": float((d < 0.05).mean()), "mean_move_m": float(d.mean())}
    return out


def fit_platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Unpenalised logistic fit y ~ expit(a + b z)."""
    def nll(t: np.ndarray) -> float:
        p = np.clip(expit(t[0] + t[1] * z), 1e-9, 1 - 1e-9)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    res = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    if not np.all(np.isfinite(res.x)):
        raise ValueError("Platt recalibration did not converge")
    return float(res.x[0]), float(res.x[1])


def recalibrate(v: np.ndarray, y: np.ndarray, folds: list, groups: np.ndarray, n_boot: int, seed: int) -> dict:
    """Second-level cross-fit (same video folds) of isotonic and Platt maps from V to dug."""
    iso, platt = np.full(len(v), np.nan), np.full(len(v), np.nan)
    ok = np.isfinite(v) & np.isfinite(y)
    for tr, te in folds:
        tr_ok, te_ok = tr[ok[tr]], te[ok[te]]
        if len(np.unique(y[tr_ok])) < 2 or not len(te_ok):
            raise ValueError("recalibration fold has a single class or no test rows")
        iso[te_ok] = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            v[tr_ok], y[tr_ok]).predict(v[te_ok])
        z = logit(np.clip(v, 1e-4, 1 - 1e-4))
        a, b = fit_platt(z[tr_ok], y[tr_ok])
        platt[te_ok] = expit(a + b * z[te_ok])
    return {"note": "maps fit on other folds' out-of-fold V; gains stay on the raw model scale",
            "raw": ev.binary_scores(v, y, groups, n_boot, seed),
            "isotonic": ev.binary_scores(iso, y, groups, n_boot, seed),
            "platt": ev.binary_scores(platt, y, groups, n_boot, seed)}
