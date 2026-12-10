"""A. WHERE: which cues visible up to contact predict where the attack goes.

Primary model: ridge (linear, standardised, median-imputed) with GroupKFold by video.
Family evidence (labelled) = drop-family refit: held-out squared-error increase when the
family is removed and the model refitted. Held-out permutation importance (per family
and per cue, 5 shuffles) is reported alongside; it is never negative for a cue the
model uses, even spuriously, so it is not used for labels. CIs: video-clustered bootstrap.
Effect sizes = ridge coefficients per natural unit with clustered-bootstrap CIs; the
labels (robust / suggestive / none) come from those coefficient tests after
Benjamini-Hochberg across every (target, cue) pair. A small regularised LightGBM is
fitted as a robustness check (held-out R2 and family importance); TreeSHAP is only a
secondary view.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from vbghost.analysis import features as F
from vbghost.analysis.modeling import (gbm, oof_predict, oof_with_permutation, ridge,
                                       standardized_ridge_coefs, tree_shap_mean_abs)
from vbghost.analysis.stats import (bh_adjust, cluster_bootstrap_mean, cluster_bootstrap_stat,
                                    label, r2, summarise_boot)

MIN_ROWS = 60
N_COEF_BOOT = 200


def _design(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray,
                                                        dict[str, list[str]], dict[str, str]]:
    sub = frame[np.isfinite(frame[target].to_numpy(float))]
    ctx, skipped = F.usable_columns(sub, F.CONTEXT)
    fams: dict[str, list[str]] = {}
    for fam, cols in F.FAMILIES.items():
        keep, sk = F.usable_columns(sub, cols)
        skipped.update(sk)
        if keep:
            fams[fam] = keep
    cols = ctx + [c for v in fams.values() for c in v]
    fams_all = {"context": ctx, **fams}
    return (sub[cols].reset_index(drop=True), sub[target].to_numpy(float),
            sub["vid"].to_numpy(), fams_all, skipped)


def _coef_table(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> list[dict[str, Any]]:
    point = standardized_ridge_coefs(X, y)
    data = X.assign(_y=y)
    boot = cluster_bootstrap_stat(
        data, groups, lambda d: standardized_ridge_coefs(d.drop(columns="_y"), d["_y"].to_numpy()),
        n_boot=N_COEF_BOOT)
    ests = summarise_boot(point, boot, len(y), len(np.unique(groups)))
    rows = []
    for c, e in zip(X.columns, ests):
        unit, step = F.UNITS.get(c, ("unit", 1.0))
        rows.append({"cue": c, "unit": unit, "step": step,
                     "effect_per_step_m": {k: (None if v is None else round(v * step, 4))
                                           if k in ("value", "lo", "hi") else v
                                           for k, v in e.as_dict().items()}})
    return rows


def _importance(deltas: dict[str, np.ndarray], groups: np.ndarray) -> dict[str, Any]:
    return {b: cluster_bootstrap_mean(v, groups).as_dict() for b, v in deltas.items()}


def analyse_target(frame: pd.DataFrame, target: str) -> dict[str, Any]:
    X, y, g, fams, skipped = _design(frame, target)
    if len(y) < MIN_ROWS or len(fams) < 2:
        return {"skipped": f"only {len(y)} rows / {len(fams)} families", "cues_skipped": skipped}
    cue_cols = [c for f, cs in fams.items() if f != "context" for c in cs]
    blocks = {**{f"family:{f}": cs for f, cs in fams.items()}, **{c: [c] for c in cue_cols}}
    oof, deltas = oof_with_permutation(ridge, X, y, g, blocks)
    ctx_oof = oof_predict(ridge, X[fams["context"]], y, g)
    gain = cluster_bootstrap_mean((y - ctx_oof) ** 2 - (y - oof) ** 2, g)
    gbm_oof, gdel = oof_with_permutation(lambda: gbm(), X, y, g,
                                         {f"family:{f}": cs for f, cs in fams.items()}, n_rep=3)
    imp = _importance(deltas, g)
    # labelled family evidence = drop-family refit (LOFO): unlike permutation importance it
    # can go negative, so a family the model merely USES (spurious weights) is not credited
    lofo = {}
    for f, cs in fams.items():
        if f == "context":
            continue
        rest = [c for c in X.columns if c not in cs]
        lofo[f] = cluster_bootstrap_mean((y - oof_predict(ridge, X[rest], y, g)) ** 2
                                         - (y - oof) ** 2, g).as_dict()
    return {
        "n": int(len(y)), "n_vid": int(len(np.unique(g))), "target_sd": round(float(y.std()), 4),
        "families": fams, "cues_skipped": skipped,
        "heldout_r2": {"ridge_full": round(r2(y, oof), 4), "ridge_context": round(r2(y, ctx_oof), 4),
                       "gbm_full": round(r2(y, gbm_oof), 4)},
        "mse_gain_over_context": gain.as_dict(),
        "family_importance": lofo,
        "family_permutation_importance": {k.split(":", 1)[1]: v for k, v in imp.items()
                                          if k.startswith("family:")},
        "cue_importance": {k: v for k, v in imp.items() if not k.startswith("family:")},
        "gbm_family_importance": {k.split(":", 1)[1]: v for k, v in _importance(gdel, g).items()},
        "shap_mean_abs_secondary": tree_shap_mean_abs(X, y),
        "coefficients": _coef_table(X, y, g),
        "_partial": _partial_data(X, y, oof),
    }


def _partial_data(X: pd.DataFrame, y: np.ndarray, oof: np.ndarray) -> dict[str, Any]:
    """Partial residuals (y minus other cues' fitted part) binned by each cue."""
    coefs = standardized_ridge_coefs(X, y)
    Xi = X.fillna(X.median())
    fitted = (Xi - Xi.mean()).to_numpy() @ coefs + y.mean()
    out: dict[str, Any] = {}
    for j, c in enumerate(X.columns):
        x = Xi[c].to_numpy()
        part = y - fitted + coefs[j] * (x - x.mean())
        edges = np.unique(np.nanpercentile(X[c], np.linspace(0, 100, 7)))
        if len(edges) < 3:
            continue
        idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
        bins = [(float(np.mean(x[idx == b])), float(np.mean(part[idx == b])),
                 float(np.std(part[idx == b]) / np.sqrt(max(1, np.sum(idx == b)))))
                for b in range(len(edges) - 1) if np.sum(idx == b) > 5]
        out[c] = {"bins": bins, "slope": float(coefs[j]), "x_mean": float(x.mean()),
                  "y_mean": float(part.mean())}
    return out


def two_d_error(frame: pd.DataFrame) -> dict[str, Any]:
    """Mean 2-D arrival error (m) of full vs context-only ridge, both coordinates."""
    lat = frame["s"] * (frame["arr_w"] - frame["att_w"])
    sub = frame.assign(lat_all=lat)
    sub = sub[np.isfinite(sub["arr_d"]) & np.isfinite(sub["lat_all"])]
    if len(sub) < MIN_ROWS:
        return {"skipped": "too few rows"}
    cols = [c for c in F.CONTEXT + [c for v in F.FAMILIES.values() for c in v]
            if c in F.usable_columns(sub, [c])[0]]
    ctx = [c for c in F.CONTEXT if c in cols]
    g = sub["vid"].to_numpy()
    err = {}
    for name, use in [("full", cols), ("context", ctx)]:
        pd_ = oof_predict(ridge, sub[use], sub["arr_d"].to_numpy(float), g)
        pw = oof_predict(ridge, sub[use], sub["lat_all"].to_numpy(float), g)
        err[name] = np.hypot(sub["arr_d"].to_numpy() - pd_, sub["lat_all"].to_numpy() - pw)
    return {"mean_err_full_m": cluster_bootstrap_mean(err["full"], g, one_sided=False).as_dict(),
            "mean_err_context_m": cluster_bootstrap_mean(err["context"], g,
                                                         one_sided=False).as_dict(),
            "reduction_m": cluster_bootstrap_mean(err["context"] - err["full"], g).as_dict()}


def run_cues(samples: pd.DataFrame) -> dict[str, Any]:
    """Run the WHERE analysis for every target and attach BH-adjusted labels."""
    frame = F.build_frame(samples)
    res: dict[str, Any] = {"targets": {}, "definitions": {
        "cross_m": "s*(arr_w - att_w), s=+1 if att_w<4.5 else -1; + = cross-court, "
                   f"middle attacks |att_w-4.5|<{F.MIDDLE_BAND} m excluded",
        "orientation": "lateral cues and image angles multiplied by s (+ = towards cross)"}}
    for t in F.TARGETS:
        res["targets"][t] = analyse_target(frame, t)
    _apply_labels(res)
    res["two_d"] = two_d_error(frame)
    return res


def _apply_labels(res: dict[str, Any]) -> None:
    """BH across all coefficient tests and, separately, all family-importance tests."""
    coef_rows = [(t, r) for t, v in res["targets"].items() for r in v.get("coefficients", [])
                 if r["cue"] not in F.CONTEXT]
    q = bh_adjust(np.array([_p(r["effect_per_step_m"]) for _, r in coef_rows]))
    for (_, r), qi in zip(coef_rows, q):
        e = r["effect_per_step_m"]
        r["q_bh"] = None if not np.isfinite(qi) else round(float(qi), 5)
        r["label"] = label(qi, _p(e), _f(e["lo"]), _f(e["hi"]))
    fam_rows = [v2 for v in res["targets"].values() for k, v2 in v.get("family_importance", {}).items()
                if k != "context"]
    qf = bh_adjust(np.array([_p(e) for e in fam_rows]))
    for e, qi in zip(fam_rows, qf):
        e["q_bh"] = None if not np.isfinite(qi) else round(float(qi), 5)
        e["label"] = label(qi, _p(e), _f(e["lo"]), _f(e["hi"]))
    res["n_tests"] = {"cue_coefficients": len(coef_rows), "family_importance": len(fam_rows)}


def _p(e: dict[str, Any]) -> float:
    return float("nan") if e.get("p") is None else float(e["p"])


def _f(x: Any) -> float:
    return float("nan") if x is None else float(x)
