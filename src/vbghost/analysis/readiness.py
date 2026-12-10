"""C. DIGGER READINESS: given distance to the ball and flight time, does the digger's
state at contact change the chance of a dig?

Two views: (1) nearest digger per attack, outcome `dug`; (2) one row per digger,
outcome = this digger made the dig. Primary model: L2-regularised logistic regression
on standardised inputs with distance, flight time and required speed (distance /
flight) as controls; odds ratios per natural step with video-clustered bootstrap CIs
and BH across every readiness test. Robustness: monotone LightGBM (dig chance can only
fall with distance and rise with flight time) with held-out permutation importance.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vbghost.analysis.features import usable_columns
from vbghost.analysis.modeling import gbm, log_loss_rows, oof_with_permutation
from vbghost.analysis.stats import (bh_adjust, cluster_bootstrap_mean, cluster_bootstrap_stat,
                                    label, summarise_boot)
from vbghost.models.coverage import FlightModel, fit_flight
from vbghost.models.features import arrival_rows

CONTROLS = ["dist", "flight", "req_speed"]
STATE = ["speed", "crouch", "knee_ang", "stance_w", "wrist_rel_hip", "hands_apart", "toward"]
STEPS = {"dist": (1.0, "m"), "flight": (5.0, "frames"), "req_speed": (0.1, "m/frame"),
         "speed": (0.05, "m/frame"), "crouch": (0.1, "ratio (higher = more upright)"),
         "knee_ang": (10.0, "deg"), "stance_w": (0.2, "torso lengths"),
         "wrist_rel_hip": (0.25, "torso lengths (+ = hands lower)"),
         "hands_apart": (0.25, "shoulder widths"),
         "toward": (0.05, "m/frame towards the arrival point")}
MIN_ROWS = 80
N_BOOT = 200


def eligible(samples: pd.DataFrame) -> pd.DataFrame:
    """Attacks where digger readiness can matter: known ``dug`` label and a labelled arrival
    that crossed the net and was not stopped by the block (same rule as the models)."""
    if "dug" not in samples.columns:
        return samples.iloc[:0]
    known = samples["dug"].astype("boolean").notna().to_numpy(dtype=bool)
    return samples[known & arrival_rows(samples).to_numpy(dtype=bool)]


def _flight_hat(samples: pd.DataFrame) -> np.ndarray:
    """Predicted flight time from attacker-to-arrival distance. The observed
    ``flight_frames`` is truncated at the touch for dug balls (outcome leakage)."""
    arr = samples[["arr_d", "arr_w"]].to_numpy(float)
    return fit_flight(samples).predict(FlightModel.attacker(samples), arr)


def digger_rows(samples: pd.DataFrame) -> pd.DataFrame:
    """One row per (attack, digger) with controls, state and outcome (new frame).

    Rows with unknown ``dug`` or no usable arrival are dropped (see :func:`eligible`).
    """
    samples = eligible(samples)
    parts = []
    arr = samples[["arr_d", "arr_w"]].to_numpy(float)
    role = samples.get("arr_track_role", pd.Series([""] * len(samples))).astype(str).to_numpy()
    dug = samples["dug"].astype("boolean").to_numpy(dtype=bool, na_value=False)
    flight = _flight_hat(samples) if len(samples) else np.zeros(0)
    for k in "LMR":
        get = lambda c: (samples[f"dig{k}_{c}"].to_numpy(float)  # noqa: E731
                         if f"dig{k}_{c}" in samples.columns else np.full(len(samples), np.nan))
        pos = np.stack([get("d"), get("w")], -1)
        m5 = np.stack([get("d_m5"), get("w_m5")], -1)
        to = arr - m5
        unit = to / (np.linalg.norm(to, axis=-1, keepdims=True) + 1e-9)
        dist = np.linalg.norm(pos - arr, axis=-1)
        parts.append(pd.DataFrame({
            "vid": samples["vid"].to_numpy(), "row": np.arange(len(samples)), "digger": k,
            "dist": dist, "flight": flight, "req_speed": dist / np.maximum(flight, 1),
            "speed": get("speed"), "crouch": get("crouch"), "knee_ang": get("knee_ang"),
            "stance_w": get("stance_w"), "wrist_rel_hip": get("wrist_rel_hip"),
            "hands_apart": get("hands_apart"),
            "toward": np.sum((pos - m5) / 5 * unit, -1),
            "y": (dug & (role == f"dig{k}")).astype(float), "dug_any": dug.astype(float)}))
    out = pd.concat(parts, ignore_index=True)
    return out[np.isfinite(out["dist"]) & np.isfinite(out["flight"])].reset_index(drop=True)


def nearest_rows(rows: pd.DataFrame) -> pd.DataFrame:
    idx = rows.groupby("row")["dist"].idxmin()
    return rows.loc[idx].assign(y=lambda d: d["dug_any"]).reset_index(drop=True)


def _logit() -> Any:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000))  # default L2 (C=1))


def _coefs(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Log-odds per 1 natural unit (de-standardised)."""
    model = _logit().fit(df[cols], df["y"].to_numpy())
    sd = model.named_steps["standardscaler"].scale_
    return model.named_steps["logisticregression"].coef_[0] / sd


def _odds_ratios(df: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
    g = df["vid"].to_numpy()
    point = _coefs(df, cols)
    boot = cluster_bootstrap_stat(df, g, lambda d: _coefs(d, cols), n_boot=N_BOOT)
    out = []
    for c, e in zip(cols, summarise_boot(point, boot, len(df), len(np.unique(g)))):
        step, unit = STEPS[c]
        out.append({"variable": c, "step": step, "unit": unit, "role":
                    "control" if c in CONTROLS else "state",
                    "or_per_step": _or(e.value * step), "or_lo": _or(e.lo * step),
                    "or_hi": _or(e.hi * step), "log_or": e.as_dict(), "p": e.as_dict()["p"]})
    return out


def _or(x: float) -> float | None:
    return None if not np.isfinite(x) else round(float(np.exp(x)), 4)


def _variant(df: pd.DataFrame) -> dict[str, Any]:
    state, skipped = usable_columns(df, STATE)
    ctrl, sk2 = usable_columns(df, CONTROLS)
    skipped.update(sk2)
    n_pos = int(df["y"].sum())
    if len(df) < MIN_ROWS or n_pos < 20 or len(df) - n_pos < 20 or not ctrl:
        return {"skipped": f"n={len(df)}, positives={n_pos}", "vars_skipped": skipped}
    cols = ctrl + state
    g = df["vid"].to_numpy()
    y = df["y"].to_numpy()
    X = df[cols].reset_index(drop=True)
    lin_oof, lin_del = oof_with_permutation(_logit, X, y, g, {c: [c] for c in state},
                                            loss=log_loss_rows, classifier=True)
    ctl_oof, _ = oof_with_permutation(_logit, X[ctrl], y, g, {}, loss=log_loss_rows,
                                      classifier=True)
    mono = [-1 if c == "dist" else 1 if c == "flight" else -1 if c == "req_speed" else 0
            for c in cols]
    gbm_oof, gbm_del = oof_with_permutation(lambda: gbm(mono, classifier=True), X, y, g,
                                            {c: [c] for c in state}, loss=log_loss_rows,
                                            classifier=True, n_rep=3)
    return {
        "n": int(len(df)), "n_vid": int(len(np.unique(g))), "positives": n_pos,
        "vars_skipped": skipped,
        "auc": {"controls_only": _auc(y, ctl_oof), "logistic": _auc(y, lin_oof),
                "gbm_monotone": _auc(y, gbm_oof)},
        "logloss_gain_over_controls": cluster_bootstrap_mean(
            log_loss_rows(y, ctl_oof) - log_loss_rows(y, lin_oof), g).as_dict(),
        "odds_ratios": _odds_ratios(df, cols),
        "perm_importance_logistic": {c: cluster_bootstrap_mean(v, g).as_dict()
                                     for c, v in lin_del.items()},
        "perm_importance_gbm": {c: cluster_bootstrap_mean(v, g).as_dict()
                                for c, v in gbm_del.items()},
    }


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    ok = np.isfinite(p)
    return round(float(roc_auc_score(y[ok], p[ok])), 4) if len(np.unique(y[ok])) == 2 else None


def run_readiness(samples: pd.DataFrame) -> dict[str, Any]:
    need = {"arr_d", "arr_w", "flight_frames", "vid"}
    if not need <= set(samples.columns):
        return {"skipped": f"missing columns {sorted(need - set(samples.columns))}"}
    rows = digger_rows(samples)
    res = {"nearest_digger": _variant(nearest_rows(rows)), "per_digger": _variant(rows),
           "notes": ["`toward` and `speed` partly reflect the digger's read of the attack, "
                     "so they are associations, not causal effects of readiness."]}
    tests = [r for v in ("nearest_digger", "per_digger") for r in res[v].get("odds_ratios", [])
             if r["role"] == "state"]
    q = bh_adjust(np.array([np.nan if r["p"] is None else r["p"] for r in tests]))
    for r, qi in zip(tests, q):
        lo, hi = r["log_or"]["lo"], r["log_or"]["hi"]
        r["q_bh"] = None if not np.isfinite(qi) else round(float(qi), 5)
        r["label"] = label(qi, np.nan if r["p"] is None else r["p"],
                           np.nan if lo is None else lo, np.nan if hi is None else hi)
    res["n_tests"] = len(tests)
    return res
