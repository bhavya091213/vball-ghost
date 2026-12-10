"""Cross-fitted orchestration: arrival CV, reach kernel, value ghost, imitation, validation.

Every per-row prediction comes from models fit on OTHER videos (grouped folds by ``vid``).
Within each outer fold the training videos are split in two halves; arrival model, reach
kernel and flight model are each fit separately on both halves. The ghost is optimised with
the half-1 models and scored with the half-2 models (honest: the scorer shares no fitted
component with the optimiser), versus optimised and scored with half 1 (naive, exposed to
the optimiser's winner's curse). Both scores are MODEL-INTERNAL; ``checks`` adds scoring at
the realised arrival point.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from vbghost.models import checks as ck
from vbghost.models import evaluate as ev
from vbghost.models.arrival import ARRIVAL_MODELS, KDEArrival, heldout_scores, make_model
from vbghost.models.coverage import (
    PRIOR_KERNEL_PARAMS, fit_flight, fit_kernel, kernel_data, predict_kernel, realised_p,
)
from vbghost.models.features import (
    CONTEXT_COLS, DIGGERS, arrival_rows, attack_zone, column_coverage, digger_positions, group_folds,
    off_positions,
    split_groups_in_half,
)
from vbghost.models.ghost import build_context, optimise_ghost, value
from vbghost.models.imitation import CANDIDATES, ImitationModel, cross_fit

log = logging.getLogger(__name__)
REQUIRED = ("vid", "clip", "arr_d", "arr_w", "arr_quality", "dug", "att_d", "att_w",
            *(f"dig{k}_{a}" for k in DIGGERS for a in ("d", "w")))


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0
    n_folds: int = 5
    arrival_models: tuple[str, ...] = ARRIVAL_MODELS
    ghost_arrival: str = "auto"  # "auto" = best held-out log-likelihood among candidates
    n_samples: int = 256
    radii: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
    headline_radius: float = 1.0
    min_sep: float = 1.0
    n_starts: int = 5
    n_iter: int = 40
    n_boot: int = 400
    mdn_max_epochs: int = 600
    imitation_candidates: tuple[str, ...] = CANDIDATES
    negative_control: bool = True  # also runs the extra controls and leak sensitivity
    leak_mode: str = "free"  # see coverage.LEAK_LOGIT_BOUNDS
    control_radii: tuple[float, ...] = (1.0, 2.0)
    notes: tuple[str, ...] = field(default_factory=tuple)


def make_arrival(name: str, cfg: PipelineConfig, seed: int):  # noqa: ANN201
    return make_model(name, seed, cfg.mdn_max_epochs)


def check_inputs(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"samples are missing required columns: {missing}")
    notes = []
    if "usable" in df.columns:
        keep = df["usable"].astype("boolean").fillna(False).to_numpy(dtype=bool)
        notes.append(f"kept {int(keep.sum())}/{len(df)} rows with usable=True")
        df = df[keep]
    complete = ~np.isnan(digger_positions(df)).any(axis=(1, 2))
    if not complete.all():
        notes.append(f"dropped {int((~complete).sum())} rows without all three digger positions")
        df = df[complete]
    if df["vid"].nunique() < 2:
        raise ValueError("need rows from at least two videos after filtering")
    watched = [*CONTEXT_COLS, *(f"dig{k}_speed" for k in DIGGERS), "flight_frames", "touched"]
    cov = column_coverage(df, watched)
    sparse = sorted(c for c, v in cov.items() if v < 0.5)
    if sparse:
        notes.append(f"columns mostly NaN (<50% coverage), effectively unused: {sparse}")
    out = df.copy()
    for col in ("dug", "touched"):
        if col in out.columns:
            out[col] = out[col].map(lambda v: np.nan if pd.isna(v) else float(bool(v)))
    n_arr = int(arrival_rows(out).sum())
    notes.append(f"rows={len(out)}, videos={out['vid'].nunique()}, usable arrival rows={n_arr}")
    if n_arr < 100:
        notes.append("WARNING: <100 usable arrival rows; every downstream number is fragile")
    for n in notes:
        log.warning(n)
    return out.reset_index(drop=True), notes


def arrival_cv(df: pd.DataFrame, folds: list, cfg: PipelineConfig) -> tuple[dict, dict]:
    """Held-out log-likelihood and mean-error of every arrival candidate; returns fits too."""
    usable = arrival_rows(df).to_numpy()
    ll = {n: np.full(len(df), np.nan) for n in cfg.arrival_models}
    err = {n: np.full(len(df), np.nan) for n in cfg.arrival_models}
    fits: dict[str, list] = {n: [] for n in cfg.arrival_models}
    for f, (tr, te) in enumerate(folds):
        tr_u, te_u = tr[usable[tr]], te[usable[te]]
        for name in cfg.arrival_models:
            model = make_arrival(name, cfg, cfg.seed + f).fit(df.iloc[tr_u])
            fits[name].append(model)
            if len(te_u):
                s = heldout_scores(model, df.iloc[te_u])
                ll[name][te_u], err[name][te_u] = s["ll"], s["err"]
    good = usable & (df["arr_quality"] == "good").to_numpy()
    vids = df["vid"].to_numpy()
    metrics: dict = {"n_rows": int(usable.sum()), "n_good": int(good.sum()), "models": {}}
    for name in cfg.arrival_models:
        metrics["models"][name] = {
            "heldout_ll_all": float(np.nanmean(ll[name][usable])),
            "heldout_ll_good": float(np.nanmean(ll[name][good])) if good.any() else float("nan"),
            "mean_err_m": float(np.nanmean(err[name][usable])),
        }
    best = max(cfg.arrival_models, key=lambda n: metrics["models"][n]["heldout_ll_all"])
    base = "kde_zone" if "kde_zone" in cfg.arrival_models else cfg.arrival_models[0]
    diff = ll[best] - ll[base]
    m = usable & np.isfinite(diff)
    metrics["best"] = best
    metrics["best_minus_kde_zone_ll"] = ev.cluster_bootstrap(
        lambda i: float(diff[m][i].mean()), vids[m], cfg.n_boot, cfg.seed)
    return metrics, fits


def _kernel_flight(train: pd.DataFrame, cfg: PipelineConfig):  # noqa: ANN202
    flight = fit_flight(train)
    return fit_kernel(kernel_data(train, flight, "dug")[0], "dug", leak_mode=cfg.leak_mode), flight


def _fold_values(df: pd.DataFrame, tr: np.ndarray, te: np.ndarray, f: int, cfg: PipelineConfig,
                 arrival_name: str, full_model, imitation_pos: np.ndarray | None,  # noqa: ANN001
                 radii: tuple[float, ...], arr_df: pd.DataFrame | None = None) -> dict:
    """One outer fold. ``arr_df`` (same rows as df) supplies the arrival models' training
    labels; default df. Kernel and flight are always fit on the real df."""
    train, test = df.iloc[tr], df.iloc[te]
    arr_train = (df if arr_df is None else arr_df).iloc[tr]
    usable = arrival_rows(arr_train).to_numpy()
    kernel, flight = _kernel_flight(train, cfg)
    h1, h2 = split_groups_in_half(train["vid"].to_numpy(), cfg.seed + 100 + f)
    k1, f1 = _kernel_flight(train[h1], cfg)
    k2, f2 = _kernel_flight(train[h2], cfg)
    a1 = make_arrival(arrival_name, cfg, cfg.seed + 200 + f).fit(arr_train[h1 & usable])
    a2 = make_arrival(arrival_name, cfg, cfg.seed + 300 + f).fit(arr_train[h2 & usable])
    seed = cfg.seed + 1000 * (f + 1)
    ctx_full = build_context(test, full_model, kernel, flight, cfg.n_samples, seed)
    ctx1 = build_context(test, a1, k1, f1, cfg.n_samples, seed + 1)
    ctx2 = build_context(test, a2, k2, f2, cfg.n_samples, seed + 2)
    actual = digger_positions(test)
    out = {"kernels": {"full": kernel, "opt": k1, "score": k2},
           "p_in_court": ctx_full.p_in_court, "V_actual": value(ctx_full, actual),
           "V_actual_opt": value(ctx1, actual), "V_actual_score": value(ctx2, actual),
           "P_real_actual": realised_p(k2, f2, test, actual)}
    if imitation_pos is not None:
        out["V_imitation"] = value(ctx2, imitation_pos[te])
        out["V_imitation_full"] = value(ctx_full, imitation_pos[te])
        out["P_real_imitation"] = realised_p(k2, f2, test, imitation_pos[te])
    for r in radii:
        res = optimise_ghost(ctx1, actual, r, cfg.min_sep, cfg.n_starts, cfg.n_iter, seed + 3)
        out[f"ghost_{r}"] = res.pos
        out[f"V_ghost_naive_{r}"] = res.v_ghost
        out[f"V_ghost_{r}"] = value(ctx2, res.pos)
        out[f"P_real_ghost_{r}"] = realised_p(k2, f2, test, res.pos)
    return out


def crossfit_values(df: pd.DataFrame, folds: list, cfg: PipelineConfig, arrival_name: str,
                    full_fits: list, imitation_pos: np.ndarray | None, radii: tuple[float, ...],
                    say: Callable[[str], None], arr_df: pd.DataFrame | None = None,
                    ) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Out-of-fold value columns; also returns per-fold {"full", "opt", "score"} kernels."""
    n = len(df)
    cols: dict[str, np.ndarray] = {}
    kernels = []
    for f, (tr, te) in enumerate(folds):
        say(f"  value fold {f + 1}/{len(folds)}")
        res = _fold_values(df, tr, te, f, cfg, arrival_name, full_fits[f], imitation_pos, radii, arr_df)
        kernels.append(res.pop("kernels"))
        for k, v in res.items():
            if k not in cols:
                cols[k] = np.full((n, *v.shape[1:]), np.nan)
            cols[k][te] = v
    return cols, kernels


def kernel_cv(df: pd.DataFrame, folds: list, cfg: PipelineConfig) -> dict:
    """Grouped-CV discrimination/calibration of the reach kernel on OBSERVED arrivals."""
    out: dict = {}
    for target in ("dug", "touched"):
        if target not in df.columns or df[target].notna().sum() < 50:
            out[target] = {"note": f"{target} missing or too sparse"}
            continue
        p = np.full(len(df), np.nan)
        params, sources = [], []
        for tr, te in folds:
            fl = fit_flight(df.iloc[tr])
            k = fit_kernel(kernel_data(df.iloc[tr], fl, target)[0], target, leak_mode=cfg.leak_mode)
            params.append([k.a, k.b, k.c, k.e, k.leak])
            sources.append(k.source)
            data, mask = kernel_data(df.iloc[te], fl, target)
            if len(data.y):
                p[te[mask]] = predict_kernel(k, data)
        y = df[target].to_numpy(dtype=float)
        par = np.array(params)
        out[target] = ev.binary_scores(p, y, df["vid"].to_numpy(), cfg.n_boot, cfg.seed) | {
            "fold_params_mean": dict(zip("abce", par[:, :4].mean(0).round(3).tolist())) | {"leak": float(par[:, 4].mean())},
            "fold_params_sd": dict(zip("abce", par[:, :4].std(0).round(3).tolist())) | {"leak": float(par[:, 4].std())},
            "fold_params": [dict(zip(("a", "b", "c", "e", "leak"), map(float, row))) for row in par],
            "fold_sources": sources,
        }
    return out


ROW_ID_COLS = ("vid", "clip", "attack_from", "dug", "dug_strict", "touched", "next_outcome",
               "att_d", "att_w", "arr_d", "arr_w", "arr_quality", "arr_track_role", "arr_floor",
               "arr_reason", "court_score", "flight_frames")


def _per_row_frame(df: pd.DataFrame, cols: dict, radii: tuple[float, ...]) -> pd.DataFrame:
    base = {c: df[c].to_numpy() for c in ROW_ID_COLS if c in df.columns}
    out = base | {"zone": attack_zone(df), "arrival_usable": arrival_rows(df).to_numpy()}
    act = digger_positions(df)
    for i, k in enumerate(DIGGERS):  # actual canonical (d, w) of digL/M/R at contact
        out[f"dig{k}_d"], out[f"dig{k}_w"] = act[:, i, 0], act[:, i, 1]
    out |= {k: v for k, v in cols.items() if not k.startswith("ghost_")}
    for r in radii:
        g = cols[f"ghost_{r}"]
        out[f"improve_{r}"] = cols[f"V_ghost_{r}"] - cols["V_actual_score"]
        out[f"improve_naive_{r}"] = cols[f"V_ghost_naive_{r}"] - cols["V_actual_opt"]
        out[f"improve_realised_{r}"] = cols[f"P_real_ghost_{r}"] - cols["P_real_actual"]
        for i, k in enumerate(DIGGERS):
            out[f"dig{k}_d_ghost_{r}"], out[f"dig{k}_w_ghost_{r}"] = g[:, i, 0], g[:, i, 1]
            out[f"dig{k}_dd_{r}"], out[f"dig{k}_dw_{r}"] = g[:, i, 0] - act[:, i, 0], g[:, i, 1] - act[:, i, 1]
    return pd.DataFrame(out)


def _headlines(df: pd.DataFrame, cols: dict, cfg: PipelineConfig, radii: tuple[float, ...]) -> dict:
    vids, zones = df["vid"].to_numpy(), attack_zone(df)
    dug = df["dug"].to_numpy(dtype=float)
    act = digger_positions(df)
    nb, s = cfg.n_boot, cfg.seed
    out = {"value_validation": ev.binary_scores(cols["V_actual"], dug, vids, nb, s)
           | {"dug_by_V_tercile": ev.tercile_rates(cols["V_actual"], dug)},
           "improvement": {}}
    # V is conditional on a ball that passes the block and lands in court: also validate there
    pts = df[["arr_d", "arr_w"]].to_numpy(dtype=float)
    in_play = arrival_rows(df).to_numpy() & np.all((pts >= -0.3) & (pts <= 9.3), axis=1)
    v_in = np.where(in_play, cols["V_actual"], np.nan)
    out["value_validation_in_play"] = ev.binary_scores(v_in, dug, vids, nb, s) | {
        "dug_by_V_tercile": ev.tercile_rates(v_in, dug)}
    # confound check: how much of V's AUC is just "how many free defenders are on court"?
    n_free = 3.0 + np.isfinite(off_positions(df)[..., 0]).sum(axis=1)
    m = np.isfinite(dug)
    out["count_only_auc"] = ev.cluster_bootstrap(
        lambda i: ev._safe_auc(dug[m][i], n_free[m][i]), vids[m], nb, s)
    for r in radii:
        out["improvement"][str(r)] = {
            "honest": ev.improvement_summary(cols[f"V_ghost_{r}"], cols["V_actual_score"], vids, nb, s),
            "naive": ev.improvement_summary(cols[f"V_ghost_naive_{r}"], cols["V_actual_opt"], vids, nb, s)}
    if "V_imitation" in cols:
        out["imitation_vs_actual"] = ev.improvement_summary(cols["V_imitation"], cols["V_actual_score"], vids, nb, s)
    hr = cfg.headline_radius if cfg.headline_radius in radii else radii[-1]
    out["role_moves_R"] = hr
    out["role_moves"] = ev.role_moves(cols[f"ghost_{hr}"], act, zones, vids, nb, s)
    rmax = max(radii)
    out["distance_outcome_R"] = rmax
    out["distance_outcome"] = ev.distance_outcome(
        cols[f"ghost_{rmax}"], act, cols[f"V_ghost_{rmax}"] - cols["V_actual_score"], dug, vids, nb, s)
    return out


def _checks(df: pd.DataFrame, folds: list, cols: dict, cfg: PipelineConfig, imit: dict) -> dict:
    vids, act = df["vid"].to_numpy(), digger_positions(df)
    dug = df["dug"].to_numpy(dtype=float)
    out = {"realised_arrival": ck.realised_check(df, cols, cfg.radii, cfg.n_boot, cfg.seed),
           "radius_cap": ck.radius_cap(cols, act, cfg.radii),
           "value_recalibrated": ck.recalibrate(cols["V_actual"], dug, folds, vids, cfg.n_boot, cfg.seed)}
    out["summary_by_R"] = ck.summarise(df, cols, cfg.radii, cfg.n_boot, cfg.seed)
    if "V_imitation" in cols:
        out["ghost_minus_imitation"] = ck.ghost_minus_imitation(df, cols, cfg.radii, cfg.n_boot, cfg.seed)
    if "role_mean" in imit["oof"]:
        out["shrinkage"] = ck.shrinkage(cols, act, imit["oof"]["role_mean"], cfg.radii)
    return out


def _fold_kernel_report(kernels: list[dict]) -> dict:
    return {which: [{k: float(getattr(kd[which], k)) for k in ("a", "b", "c", "e", "leak")} for kd in kernels]
            for which in ("full", "opt", "score")}


def run(samples: pd.DataFrame, cfg: PipelineConfig = PipelineConfig(),
        say: Callable[[str], None] = log.info, fit_final: bool = True) -> tuple[pd.DataFrame, dict, dict]:
    """Full cross-fitted run. Returns (per-row ghosts frame, metrics, final models)."""
    df, notes = check_inputs(samples)
    folds = group_folds(df["vid"].to_numpy(), cfg.n_folds, cfg.seed)
    say("arrival model CV")
    arr_metrics, fits = arrival_cv(df, folds, cfg)
    name = arr_metrics["best"] if cfg.ghost_arrival == "auto" else cfg.ghost_arrival
    say(f"  best arrival model: {arr_metrics['best']}; ghost uses {name}")
    say("reach kernel CV")
    kern_metrics = kernel_cv(df, folds, cfg)
    say("imitation CV")
    imit = cross_fit(df, folds, cfg.seed, cfg.imitation_candidates, say)
    say("value ghost cross-fit")
    cols, fold_kernels = crossfit_values(df, folds, cfg, name, fits[name], imit["oof"][imit["best"]],
                                         cfg.radii, say)
    metrics = {"config": asdict(cfg), "notes": notes, "n_folds": len(folds), "ghost_arrival_model": name,
               "arrival": arr_metrics, "kernel": kern_metrics,
               "imitation": {"errors_m": imit["errors"], "best": imit["best"]},
               **_headlines(df, cols, cfg, cfg.radii), **_checks(df, folds, cols, cfg, imit),
               "fold_kernels": _fold_kernel_report(fold_kernels)}
    if cfg.negative_control:
        from vbghost.models import controls

        metrics["controls"] = controls.run_all(df, folds, cfg, name, fits, imit["oof"][imit["best"]], say)
    if not fit_final:
        return _per_row_frame(df, cols, cfg.radii), metrics, {}
    say("final models on all data")
    usable = arrival_rows(df)
    flight = fit_flight(df)
    final = {"arrival": make_arrival(name, cfg, cfg.seed).fit(df[usable]),
             "arrival_baseline": KDEArrival(by_zone=True).fit(df[usable]), "flight": flight,
             "kernel_dug": fit_kernel(kernel_data(df, flight, "dug")[0], "dug", leak_mode=cfg.leak_mode),
             "imitation": ImitationModel(imit["best"], cfg.seed).fit(df[~np.isnan(digger_positions(df)).any(axis=(1, 2))])}
    if "touched" in df.columns and df["touched"].notna().sum() >= 50:
        final["kernel_touched"] = fit_kernel(kernel_data(df, flight, "touched")[0], "touched",
                                             leak_mode=cfg.leak_mode)
    metrics["final_kernel_dug"] = asdict(final["kernel_dug"])
    metrics["kernel_source"] = final["kernel_dug"].source
    metrics["kernel_source_folds"] = [k["full"].source for k in fold_kernels]
    if final["kernel_dug"].source == "prior":
        metrics["kernel_prior_params"] = dict(PRIOR_KERNEL_PARAMS)
    return _per_row_frame(df, cols, cfg.radii), metrics, final
