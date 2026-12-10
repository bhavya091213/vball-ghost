"""Section 5 (Results): tables and value-conditional prose generated from metrics/ghosts."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from vbghost.viz.fig_court import shift_table
from vbghost.viz.fig_stats import improvement_table
from vbghost.viz import evidence as ev
from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger, auc_sentence, fmt_ci, fmt_num, gain_sentence, md_table
from vbghost.viz.paper_controls import controls_section, leak_section, movement_section, robustness_section
from vbghost.viz.paper_evidence import naive_vs_honest, sober_reading
from vbghost.viz.results import CI, DIGGERS, RADII, ZONE_SHORT, ZONES, Results, as_ci, as_float, get
from vbghost.viz.style import DIGGER_NAMES

SEC = "5 Results"


def _ci_row(est: float, lo: float, hi: float, unit: str = "", digits: int = 1) -> str:
    if est != est:  # NaN
        return NOT_ESTIMABLE
    return fmt_ci(CI(est, lo, hi), digits=digits, unit=unit)


def calibration_table(m: Mapping[str, Any], led: Ledger) -> str:
    rows = []
    for which in ("raw", "isotonic", "platt"):
        b = ev.calibration(m, which)
        if b is None:
            continue
        skill, mp, base = (as_float(b.get(k)) for k in ("brier_skill", "mean_p", "base_rate"))
        rows.append([which, fmt_ci(as_ci(b.get("auc")), digits=2), fmt_ci(as_ci(b.get("brier")), digits=3),
                     fmt_num(as_float(b.get("brier_base_rate")), 3), fmt_num(skill, 2), fmt_num(mp, 2),
                     fmt_num(base, 2)])
    led.add(SEC, "value_recalibrated.{raw,isotonic,platt}", "table", "Brier skill < 0 -> worse than base rate")
    if not rows:
        return "Value-model calibration is not estimable."
    note = get(m, "value_recalibrated.note")
    return "\n\n".join([md_table(["Value model", "AUC (95% CI)", "Brier (95% CI)", "Brier, base rate",
                                    "Brier skill", "Mean V", "Observed dig rate"], rows),
                         f"Recalibration: {note or 'maps fitted on other folds'}. All gains in this paper "
                         "stay on the raw model scale."])


def improvement_section(m: Mapping[str, Any], led: Ledger, headline: str) -> str:
    tab = improvement_table(m)
    rows = []
    for r in RADII:
        h = tab[(tab["radius"] == float(r)) & (tab["kind"] == "honest")].iloc[0]
        n = tab[(tab["radius"] == float(r)) & (tab["kind"] == "naive")].iloc[0]
        share = _ci_row(h["share"] * 100, h["share_lo"] * 100, h["share_hi"] * 100, "%", 0).replace(" %", "%")
        med = NOT_ESTIMABLE if h["median"] != h["median"] else f"{h['median']:.1f}"
        rows.append([f"{float(r):.1f}", _ci_row(h["est"], h["lo"], h["hi"]), share, med,
                     _ci_row(n["est"], n["lo"], n["hi"])])
        led.add(SEC, f"improvement.{r}.honest/naive", rows[-1][1], "table cell, no prose")
    table = md_table(["R (m)", "Model-internal mean gain (pp)", "Share > 5 pp", "Median (pp)",
                      "Naive in-sample gain (pp)"], rows)
    honest = ev.gain_ci(m, "honest", headline)
    led.add(SEC, f"improvement.{headline}.honest.mean_pp", fmt_ci(honest, unit="pp"),
            "gain_sentence with model-internal scope")
    return "\n\n".join([
        table, gain_sentence(honest, f"model-internal mean gain at R = {headline} m"),
        naive_vs_honest(m, headline) + " The naive estimate scores the ghost with the same model "
        "that chose it and is shown only to quantify optimism.",
        "**Whole-pipeline reruns next to the clustered CI.**", robustness_section(m, led),
        "**How hard the optimiser pushes.**", movement_section(m, led)])


def checks_section(m: Mapping[str, Any], led: Ledger) -> str:
    rows = []
    for name, path in (("Value model, all labelled digs", "value_validation.auc"),
                       ("Value model, ball in play", "value_validation_in_play.auc"),
                       ("Digger-count-only baseline", "count_only_auc"),
                       ("Reach kernel (dug), held-out", "kernel.dug.auc"),
                       ("Reach kernel (touched), held-out", "kernel.touched.auc")):
        ci = as_ci(get(m, path))
        n = get(m, path.rsplit(".", 1)[0] + ".n") if "." in path else None
        rows.append([name, fmt_ci(ci, digits=2), str(n) if n is not None else "-"])
        led.add(SEC, path, rows[-1][1], "AUC: 'better than chance' only if CI lower bound > 0.5")
    arr = get(m, "arrival.models", {}) or {}
    arr_rows = [[k, f"{as_float(v.get('heldout_ll_all')) or float('nan'):.2f}",
                 f"{as_float(v.get('mean_err_m')) or float('nan'):.2f}"]
                for k, v in arr.items() if isinstance(v, Mapping)]
    best = get(m, "arrival.best", NOT_ESTIMABLE)
    gap = as_ci(get(m, "arrival.best_minus_kde_zone_ll"))
    led.add(SEC, "arrival.best / best_minus_kde_zone_ll", f"{best}; {fmt_ci(gap, digits=2)}",
            "zone-conditional KDE is the reference; 'improves on it' only if CI excludes 0")
    gap_s = ("The best arrival model does not reliably beat the zone-conditional KDE "
             f"(log-likelihood difference {fmt_ci(gap, digits=2)})." if gap is None or not gap.excludes_zero
             else f"The best arrival model ({best}) differs from the zone KDE by {fmt_ci(gap, digits=2)} nats.")
    out = ["**Arrival model (held-out, grouped by video).**",
           md_table(["Model", "Held-out log-lik. per arrival", "Mean error (m)"], arr_rows)
           if arr_rows else "Arrival model comparison not estimable.", gap_s, "",
           "**Discrimination checks.**", md_table(["Check", "AUC (95% CI)", "n"], rows), "",
           auc_sentence(as_ci(get(m, "value_validation.auc")), "the value of the actual positions vs. "
                        "observed dig success"), "", "**Calibration of the value model.**",
           calibration_table(m, led)]
    corr = as_ci(get(m, "distance_outcome.corr_displacement_dug"))
    led.add(SEC, "distance_outcome.corr_displacement_dug", fmt_ci(corr, digits=2), "CI includes 0 -> none")
    if corr is not None:
        word = ("no reliable association" if not corr.excludes_zero else
                "a positive association" if corr.est > 0 else "a negative association")
        out.append(f"Distance between actual and ghost positions (R = {get(m, 'distance_outcome_R', '?')} m) "
                   f"vs. dig success: correlation {fmt_ci(corr, digits=2)}, {word}.")
    notes = get(m, "notes", []) or []
    if notes:
        out.append("Pipeline notes: " + "; ".join(str(n) for n in notes) + ".")
    return "\n\n".join(out)


def _shift_phrase(dd: CI | None, dw: CI | None) -> str:
    bits = []
    if dd is not None and dd.excludes_zero:
        bits.append(f"{abs(dd.est):.2f} m {'deeper' if dd.est > 0 else 'closer to the net'}")
    if dw is not None and dw.excludes_zero:
        bits.append(f"{abs(dw.est):.2f} m towards the defenders' {'right' if dw.est > 0 else 'left'}")
    return " and ".join(bits) if bits else "no reliable shift"


def shifts_section(m: Mapping[str, Any], led: Ledger) -> str:
    rm = get(m, "role_moves", {}) or {}
    tab = shift_table(rm)
    if tab.empty:
        return "Per-digger shifts are not estimable from the result files."
    rows: list[list[str]] = []
    takeaways: dict[str, list[str]] = {}
    for zone in ("all",) + ZONES:
        if zone not in rm:
            continue
        for k in DIGGERS:
            dd = as_ci(get(rm, (zone, f"dig{k}", "mean_dd")))
            dw = as_ci(get(rm, (zone, f"dig{k}", "mean_dw")))
            phrase = _shift_phrase(dd, dw)
            rows.append([ZONE_SHORT[zone], DIGGER_NAMES[k], fmt_ci(dd, 2), fmt_ci(dw, 2), phrase])
            if zone != "all" and phrase != "no reliable shift":
                takeaways.setdefault(zone, []).append(f"{DIGGER_NAMES[k]} {phrase}")
    led.add(SEC, "role_moves.<zone>.dig<k>.mean_dd/mean_dw", "per row",
            "phrase only for components whose CI excludes 0; else 'no reliable shift'")
    r = get(m, "role_moves_R", "?")
    text = [md_table(["Attack", "Digger", "dd (m, + deeper)", "dw (m, + to defenders' right)",
                      "Reading"], rows)]
    if takeaways:
        text.append(f"Model-recommended shifts (R = {r} m; model-internal, only shift components whose CI excludes 0):")
        text.append("\n".join(f"- Against {ZONE_SHORT[z]} attacks: " + "; ".join(v) + "."
                              for z, v in takeaways.items()))
    else:
        text.append(f"Model-recommended shifts (R = {r} m): no zone-specific shift is reliable.")
    most = get(rm, "all.moves_most")
    if most:
        text.append(f"Averaged over all attacks the {DIGGER_NAMES.get(str(most)[-1], most)} moves furthest.")
    return "\n\n".join(text)


def results_markdown(res: Results, led: Ledger, fig: Callable[[str, str], str]) -> str:
    m = res.metrics
    headline = f"{as_float(get(m, 'config.headline_radius')) or 1.0:.1f}"
    return "\n\n".join([
        "## 5 Results",
        "### 5.1 What the evidence supports",
        *sober_reading(m, headline, led, SEC),
        fig("evidence_by_radius", "Left: model-internal gain (ghost - actual), ghost - imitation, and "
            "the realised-arrival check (all arrivals, biased towards actual positions; independent "
            "arrivals only) by movement radius R, mean in pp with 95% video-bootstrap CI. Right: the "
            f"same quantities for the controls and leak modes at R = {headline} m."),
        "### 5.2 Model checks", checks_section(m, led),
        "### 5.3 Model-internal gain by movement radius", improvement_section(m, led, headline),
        fig("improvement_vs_radius", "Model-internal mean gain in expected dig probability of the ghost "
            "over the actual positions, by movement radius R. Split-half = optimised and scored by "
            "models sharing no fitted component; naive = in-sample."),
        "### 5.4 Controls and leak sensitivity", controls_section(m, led),
        "**Leak sensitivity.**", leak_section(m, led),
        "### 5.5 Where does the optimiser move the diggers?",
        fig(f"radar_R{headline}", f"Mean actual (hollow) and ghost (filled) positions by attack zone, "
            f"R = {headline} m. Canonical frame: net at top, d metres from the net, w from the "
            "defenders' left sideline."),
        shifts_section(m, led),
        fig("digger_shifts", "Mean model-recommended shift per digger and zone with 95% bootstrap CI "
            "(resampling videos). Accent = CI excludes zero. These are model-internal "
            "recommendations, not shown to dig more balls (Section 5.1)."),
        fig("arrival_heatmaps", "Smoothed density of usable arrival points by attack zone, with mean "
            "actual digger positions."),
        "### 5.6 Examples",
        fig("examples", "Example clips (good court calibration, good arrival quality, a deep back "
            "row), ranked by model-internal gain; titles also give the realised-arrival change when "
            "the arrival point is usable. Left: top-down view; right: broadcast frame at contact with "
            "positions drawn through the court homography when it is valid for that frame."),
    ])
