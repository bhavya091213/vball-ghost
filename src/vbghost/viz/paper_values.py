"""Scalar values substituted into the editable templates (``{{key}}`` in paper/templates)."""
from __future__ import annotations

from vbghost.viz import evidence as ev
from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger, fmt_ci, fmt_num, fmt_spread
from vbghost.viz.paper_evidence import conclusion_text
from vbghost.viz.results import Results, as_ci, as_float, get


def _share(series_bool) -> float | None:
    s = series_bool.dropna()
    return float(s.mean()) if len(s) else None


def data_values(res: Results, led: Ledger) -> dict[str, str]:
    g = res.ghosts
    sec = "3 Data"
    if g is None:
        return {k: NOT_ESTIMABLE for k in ("n_rows", "n_videos", "n_arrival_usable", "n_arrival_good",
                                           "kill_share", "dug_share", "n_zone_table")}
    usable = g["arrival_usable"].fillna(False).astype(bool) if "arrival_usable" in g else g["arr_d"].notna()
    good = usable & (g.get("arr_quality").astype(str) == "good") if "arr_quality" in g else usable
    kill = _share(g["next_outcome"].astype(str).eq("kill")) if "next_outcome" in g else None
    dug = _share(g["dug_strict"].astype("boolean")) if "dug_strict" in g else None
    zones = g["zone"].value_counts().to_dict() if "zone" in g else {}
    return {
        "n_rows": led.add(sec, "len(ghosts)", str(len(g)), "count of usable spike samples"),
        "n_videos": led.add(sec, "ghosts.vid.nunique()", str(g["vid"].nunique()), "matches/videos"),
        "n_arrival_usable": led.add(sec, "ghosts.arrival_usable.sum()", str(int(usable.sum())),
                                    "rows that train/evaluate the arrival model"),
        "n_arrival_good": led.add(sec, "arrival_usable & arr_quality=='good'", str(int(good.sum())), ""),
        "kill_share": led.add(sec, "mean(next_outcome=='kill')",
                              NOT_ESTIMABLE if kill is None else f"{100 * kill:.0f}%",
                              "quoted as the kill rate; limitation text says kills are rare"),
        "dug_share": led.add(sec, "mean(dug_strict)",
                             NOT_ESTIMABLE if dug is None else f"{100 * dug:.0f}%", ""),
        "n_zone_table": ", ".join(f"{k}: {v}" for k, v in sorted(zones.items())) or NOT_ESTIMABLE,
    }


def config_values(res: Results, led: Ledger) -> dict[str, str]:
    m = res.metrics
    sec = "4 Method"
    radii = get(m, "config.radii")
    return {
        "radii": led.add(sec, "metrics.config.radii",
                         ", ".join(f"{r:g}" for r in radii) if isinstance(radii, list) else NOT_ESTIMABLE, ""),
        "headline_R": led.add(sec, "metrics.config.headline_radius",
                              fmt_num(as_float(get(m, "config.headline_radius"))), ""),
        "n_folds": led.add(sec, "metrics.n_folds", str(get(m, "n_folds", NOT_ESTIMABLE)), ""),
        "n_mc": led.add(sec, "metrics.config.n_samples", str(get(m, "config.n_samples", NOT_ESTIMABLE)),
                        "Monte-Carlo arrival draws per sample"),
        "min_sep": led.add(sec, "metrics.config.min_sep", fmt_num(as_float(get(m, "config.min_sep"))), ""),
        "n_boot": led.add(sec, "metrics.config.n_boot", str(get(m, "config.n_boot", NOT_ESTIMABLE)), ""),
        "ghost_arrival_model": led.add(sec, "metrics.ghost_arrival_model",
                                       str(get(m, "ghost_arrival_model", NOT_ESTIMABLE)), ""),
        "kernel_source": led.add(sec, "metrics.kernel_source", str(get(m, "kernel_source", NOT_ESTIMABLE)),
                                 "'prior' means the reach kernel was NOT fitted to data"),
        "imitation_best": led.add(sec, "metrics.imitation.best", str(get(m, "imitation.best", NOT_ESTIMABLE)), ""),
        "seed": str(get(m, "config.seed", NOT_ESTIMABLE)),
    }


def _abs_realised(m: dict, r: str) -> str:
    ra = get(m, "realised_arrival", {}) or {}
    allc, ind = ev.gain_ci(m, "realised_all", r), ev.gain_ci(m, "realised_independent", r)
    if allc is None and ind is None:
        return "A check at the observed arrival point is not estimable."
    return (f"Scored at the ball's observed arrival point instead, the ghost changes the dig probability "
            f"by {fmt_ci(allc, unit='pp')} over all {ev.gain_n(m, 'realised_all', r) or '?'} usable "
            "arrivals (biased towards the actual positions, because a touched ball's arrival label is "
            f"the toucher's feet) and by {fmt_ci(ind, unit='pp')} over the "
            f"{ev.gain_n(m, 'realised_independent', r) or '?'} independent arrivals from "
            f"{ra.get('n_independent_videos', '?')} videos.")


def _abs_calibration(m: dict) -> str:
    raw, platt = ev.calibration(m, "raw"), ev.calibration(m, "platt")
    if raw is None:
        return "Calibration of the value model is not estimable."
    brier, base = as_ci(raw.get("brier")), as_float(raw.get("brier_base_rate"))
    num = lambda x, d: NOT_ESTIMABLE if x is None else f"{x:.{d}f}"  # noqa: E731
    worse = (as_float(raw.get("brier_skill")) or 0) < 0
    auc = as_ci(raw.get("auc"))
    verb = "does not reliably discriminate" if auc is None or auc.lo <= 0.5 else "discriminates"
    text = (f"The value model {verb} observed digs (AUC {fmt_ci(auc, digits=2)}); its "
            f"Brier score is {num(brier.est if brier else None, 3)} vs. {num(base, 3)} for the "
            f"constant base rate{' (worse)' if worse else ''}, and mean V is "
            f"{num(as_float(raw.get('mean_p')), 2)} vs. an observed dig rate of "
            f"{num(as_float(raw.get('base_rate')), 2)}.")
    if platt is not None:
        pb = as_ci(platt.get("brier"))
        text += (f" Cross-fold Platt recalibration brings the Brier score to "
                 f"{num(pb.est if pb else None, 3)} (AUC {num(get(platt, 'auc.est'), 2)}); gains are "
                 "reported on the raw scale.")
    return text


def abstract_values(res: Results, led: Ledger) -> dict[str, str]:
    m = res.metrics
    r = f"{as_float(get(m, 'config.headline_radius')) or 1.0:.1f}"
    sec = "Abstract"
    honest, naive = ev.gain_ci(m, "honest", r), ev.gain_ci(m, "naive", r)
    gmi, share = ev.gain_ci(m, "ghost_minus_imitation", r), ev.imitation_share(m, r)
    seed = ev.robust_stats(m, "seed", "ghost_minus_imitation", r)
    kde = ev.control_ci(m, "kde_uncond", "honest", r)
    for key, val in ((f"improvement.{r}.honest.mean_pp", fmt_ci(honest, unit="pp")),
                     (f"ghost_minus_imitation.{r}.mean_pp", fmt_ci(gmi, digits=2, unit="pp")),
                     (f"robustness.seed.{r}.ghost_minus_imitation", fmt_spread(seed)),
                     (f"controls.kde_uncond.by_R.{r}.honest", fmt_ci(kde, unit="pp"))):
        led.add(sec, key, val, "see section 5.1 rules (paper_evidence.py)")
    gain = (f"Under the model, the ghost raises the expected dig probability at R = {r} m by "
            f"{fmt_ci(honest, unit='pp')} (naive in-sample {fmt_ci(naive, unit='pp')}); this is a "
            "model-internal estimate, not an observed change in digs.")
    lead = "Most of it is imitation of average positioning: a" if share is not None and share >= 0.5 else "A"
    imit = (f"{lead} context-only imitation baseline "
            f"captures {NOT_ESTIMABLE if share is None else f'{100 * share:.0f}%'} of the gain, and "
            f"the ghost beats it by {fmt_ci(gmi, digits=2, unit='pp')}, "
            + ("a margin whose sign whole-pipeline seed reruns do not reproduce "
               if seed is None or seed["min"] <= 0 or seed["max"] < 0 or gmi is None or gmi.lo <= 0
               else "a margin that whole-pipeline seed reruns reproduce ")
            + f"({fmt_spread(seed)}).")
    control = (f"A context-free arrival density gives the same model-internal gain "
               f"({fmt_ci(kde, unit='pp')}), so the gain does not need attack context."
               if kde and honest and kde.hi >= honest.lo else
               f"A context-free arrival density gives {fmt_ci(kde, unit='pp')}.")
    concl = conclusion_text(m, r, led, sec).replace("**Conclusion.** ", "")
    return {"abstract_gain": gain, "abstract_imitation": imit,
            "abstract_realised": _abs_realised(m, r), "abstract_calibration": _abs_calibration(m),
            "abstract_control": control, "abstract_conclusion": concl, "headline_R_key": r}


def limitation_values(res: Results, led: Ledger) -> dict[str, str]:
    m, sec = res.metrics, "7 Limitations"
    r = f"{as_float(get(m, 'config.headline_radius')) or 1.0:.1f}"
    raw = ev.calibration(m, "raw") or {}
    auc, skill = as_ci(raw.get("auc")), as_float(raw.get("brier_skill"))
    disc = (NOT_ESTIMABLE if auc is None else "its discrimination of observed digs is not "
            "distinguishable from chance" if auc.lo <= 0.5 else "it discriminates observed digs above chance")
    cal = ("" if skill is None else " and its Brier score is worse than the base rate's" if skill < 0
           else " and its Brier score is no worse than the base rate's")
    led.add(sec, "value_recalibrated.raw.auc / brier_skill", f"{fmt_ci(auc, digits=2)}; {skill}", "conditional")
    folds = get(m, "kernel.dug.fold_params", []) or []
    leaks = [x for x in (as_float(get(p, "leak")) for p in folds) if x is not None]
    cs = [x for x in (as_float(get(p, "c")) for p in folds) if x is not None]
    kern = (f"the fitted leak ranges from {min(leaks):.2f} to {max(leaks):.2f} across folds and the "
            f"flight-time term c sits at its bound of 0 in {sum(c == 0 for c in cs)} of {len(cs)} folds."
            if leaks and cs else "per-fold kernel parameters are not available.")
    share = ev.imitation_share(m, r)
    imit = (NOT_ESTIMABLE + "." if share is None else
            f"The imitation baseline reproduces {100 * share:.0f}% of the model-internal gain at R = {r} m"
            + (", so the ghost is better read as 'stand where an average professional team stands' than "
               "as an optimal positioning." if share >= 0.5 else "."))
    n_ind = ev.gain_n(m, "realised_independent", r)
    return {"limit_value_model": f"{disc}{cal} (Section 5.2).", "limit_kernel": kern,
            "limit_imitation": imit, "n_realised_independent": NOT_ESTIMABLE if n_ind is None else str(n_ind)}


def all_values(res: Results, led: Ledger) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in (data_values(res, led), config_values(res, led), abstract_values(res, led),
                 limitation_values(res, led)):
        out.update(part)
    return out
