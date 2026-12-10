"""Section 5 tables: controls, leak sensitivity, robustness reruns, radius cap and shrinkage."""
from __future__ import annotations

from typing import Any, Mapping

from vbghost.viz import evidence as ev
from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger, fmt_ci, fmt_spread, md_table
from vbghost.viz.results import RADII, as_ci, as_float, get

SEC = "5 Results"


def _num(x: float | None, digits: int = 2) -> str:
    return NOT_ESTIMABLE if x is None else f"{x:.{digits}f}"


def controls_section(m: Mapping[str, Any], led: Ledger) -> str:
    radii = ev.control_radii(m)
    if not radii or get(m, "controls") is None:
        return "Controls are not available in the result files."
    rows = []
    for name in ("main",) + ev.CONTROLS:
        for r in radii:
            cells = [fmt_ci(ev.control_ci(m, name, k, r), digits=2) if not (
                name == "shuffled_all" and k == "ghost_minus_imitation") else "-" for k in ev.KINDS]
            auc = as_ci(get(m, "value_validation.auc") if name == "main" else
                        get(ev.control_block(m, name), "value_auc"))
            rows.append([ev.CONTROL_LABELS[name], r] + cells + [fmt_ci(auc, digits=2)])
    led.add(SEC, "controls.<name>.by_R.<r>.*", "table", "kde_uncond vs main: overlap -> no context needed")
    main1, r0 = ev.gain_ci(m, "honest", radii[0]), radii[0]
    kde = ev.control_ci(m, "kde_uncond", "honest", r0)
    perm = ev.control_ci(m, "arrival_permuted", "honest", r0)
    shuf = ev.control_ci(m, "shuffled_all", "honest", r0)
    lines = [
        md_table(["Run", "R (m)", "Model-internal gain (pp)", "Ghost - imitation (pp)",
                  "Realised, all (pp)", "Realised, independent (pp)", "Value AUC"], rows),
        f"*Context-free arrival (kde_uncond)* keeps the real reach kernel and flight model but uses "
        f"one arrival density for every attack. *Arrival permuted* keeps the kernel but trains only "
        f"the arrival models on arrival points permuted across rows: its model-internal gain at R = "
        f"{r0} m is {fmt_ci(perm, unit='pp')} against {fmt_ci(main1, unit='pp')} on the main run. "
        + ("Neither control removes the gain, so it does not depend on attack-specific arrival "
           "information." if perm and main1 and kde and perm.hi >= main1.lo and kde.hi >= main1.lo else
           "At least one of these controls lowers the gain (non-overlapping intervals), so part of it "
           "uses attack-specific arrivals."),
        f"*All arrival columns shuffled* shuffles every arrival column for every model, so the reach "
        f"kernel is refit on noise and flattens (gain {fmt_ci(shuf, unit='pp')}). It only shows that "
        "the pipeline does not manufacture gains from a meaningless value function; it does not test "
        "whether attack context matters.",
    ]
    return "\n\n".join(lines)


def _c_at_bound(params: list[Any]) -> str:
    cs = [as_float(get(p, "c")) for p in params if isinstance(p, Mapping)]
    cs = [c for c in cs if c is not None]
    return f"{sum(abs(c) < 1e-9 for c in cs)}/{len(cs)}" if cs else NOT_ESTIMABLE


def leak_section(m: Mapping[str, Any], led: Ledger) -> str:
    radii = ev.control_radii(m) or ["1.0"]
    fk = get(m, "final_kernel_dug", {}) or {}
    folds = get(m, "kernel.dug.fold_params", []) or []
    fleaks = [as_float(get(p, "leak")) for p in folds]
    fleaks = [x for x in fleaks if x is not None]
    modes = (("leak fixed at 0", "leak_zero"), ("leak fitted freely (main)", "main"),
             ("leak at the old upper bound", "leak_old"))
    rows = []
    for label, name in modes:
        leak = (as_float(fk.get("leak")) if name == "main" else
                as_float(get(ev.control_block(m, name), "kernel_score_mean.leak")))
        cells = [fmt_ci(ev.control_ci(m, name, "honest", r), digits=2) for r in radii]
        rows.append([label, _num(leak)] + cells)
    led.add(SEC, "controls.leak_sensitivity.{zero,old} / final_kernel_dug.leak", "table",
            "c reported as 'at its bound 0' when the fitted value is exactly 0")
    c = as_float(fk.get("c"))
    c_s = (NOT_ESTIMABLE if c is None else
           "c is still at its bound of 0, so the fitted kernel has no flight-time dependence" if c == 0
           else f"c = {c:.2f}, so reach shrinks for short flights")
    fold_s = (f"Per-fold leak (full training data) ranges from {min(fleaks):.2f} to {max(fleaks):.2f}; c "
              f"sits at 0 in {_c_at_bound(folds)} folds." if fleaks else
              "Per-fold kernel parameters are not available.")
    halves = [p for k in ("opt", "score") for p in (get(m, ("fold_kernels", k)) or [])]
    hleaks = [x for x in (as_float(get(p, "leak")) for p in halves) if x is not None]
    if hleaks:
        fold_s += (f" The split-half kernels (optimiser and scorer) are less stable: leak "
                   f"{min(hleaks):.2f} to {max(hleaks):.2f}, c at 0 in {_c_at_bound(halves)}.")
    return "\n\n".join([
        md_table(["Leak mode", "leak (final / mean scorer kernel)"]
                 + [f"Model-internal gain R = {r} m (pp)" for r in radii], rows),
        f"The leak (the probability that a ball is kept in play without any digger reaching it) is now "
        f"fitted freely in (0, 0.9); the final kernel has leak {_num(as_float(fk.get('leak')))} and "
        f"{c_s}. {fold_s} The leak is therefore not a small floor: with leak L, a share L of balls "
        "counts as dug whatever the positions, which caps how much repositioning can change V. "
        "Fixing it at 0 or at the old bound changes the model-internal gain as shown."])


def robustness_section(m: Mapping[str, Any], led: Ledger) -> str:
    radii = [r for r in RADII if get(m, ("robustness", "seed", "by_R", r))] or ["1.0"]
    rows = []
    for kind in ev.KINDS:
        for r in radii:
            rows.append([ev.KIND_LABELS[kind], r, fmt_ci(ev.gain_ci(m, kind, r), digits=2),
                         fmt_spread(ev.robust_stats(m, "seed", kind, r)),
                         fmt_spread(ev.robust_stats(m, "video_bootstrap", kind, r))])
    led.add(SEC, "robustness.{seed,video_bootstrap}.by_R", "table", "spreads shown next to clustered CI")
    fails = [f"{s}: {get(m, ('robustness', s, 'n_failed'), '?')} failed" for s in ("seed", "video_bootstrap")]
    return "\n\n".join([
        md_table(["Quantity", "R (m)", "Main run, clustered 95% CI", "Seed reruns",
                  "Video-bootstrap refits"], rows),
        "Seed reruns repeat the whole pipeline (folds, arrival models, kernels, optimisation) with new "
        "random seeds; video-bootstrap refits repeat it on resampled videos. The clustered bootstrap CI "
        "of the main run holds the fitted models fixed, so it understates the uncertainty when the "
        f"rerun spread is wider ({'; '.join(fails)})."])


def movement_section(m: Mapping[str, Any], led: Ledger) -> str:
    rows = []
    for r in RADII:
        cap, sh = get(m, ("radius_cap", r), {}) or {}, get(m, ("shrinkage", r), {}) or {}
        if not cap and not sh:
            continue
        share = as_float(cap.get("share_at_cap"))
        rows.append([r, NOT_ESTIMABLE if share is None else f"{100 * share:.0f}%",
                     _num(as_float(cap.get("mean_move_m"))), _num(as_float(sh.get("pooled"))),
                     " / ".join(_num(as_float(sh.get(f"dig{k}"))) for k in "LMR")])
    if not rows:
        return "Radius-cap and shrinkage diagnostics are not available."
    led.add(SEC, "radius_cap.<r>.share_at_cap / shrinkage.<r>", "table", "descriptive")
    return "\n\n".join([
        md_table(["R (m)", "Moves at the radius cap", "Mean move (m)", "Shrinkage corr. (pooled)",
                  "Shrinkage corr. L / M / R"], rows),
        "*Moves at the radius cap* is the share of digger moves that end on the R-metre limit: when "
        "it is high the optimiser wants to go further than allowed and the gain is set by R. "
        "*Shrinkage corr.* is the correlation between the ghost displacement and the gap between the "
        "out-of-fold league-average role position and the actual one: a high value means the ghost "
        "mostly pulls diggers towards average positioning."])
