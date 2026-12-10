"""The sober reading of the ghost results, shared by the abstract and section 5.1.

Order (fixed): model-internal gain -> ghost minus imitation -> realised-arrival check ->
calibration -> context control -> conditional plain-English conclusion. Every number is read
from metrics.json through ``vbghost.viz.evidence``; every sentence is conditional on it.
"""
from __future__ import annotations

from typing import Any, Mapping

from vbghost.viz import evidence as ev
from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger, compare_sentence, fmt_ci, fmt_spread
from vbghost.viz.results import CI, as_ci, as_float, get


def _ci_word(ci: CI | None) -> str:
    if ci is None:
        return "not estimable"
    if not ci.excludes_zero:
        return "the interval includes zero"
    return "the interval is above zero" if ci.est > 0 else "the interval is below zero"


def model_internal_text(m: Mapping[str, Any], r: str, led: Ledger, sec: str) -> str:
    honest, naive = ev.gain_ci(m, "honest", r), ev.gain_ci(m, "naive", r)
    led.add(sec, f"summary_by_R.{r}.honest.mean_pp", fmt_ci(honest, unit="pp"),
            "always labelled model-internal (scored by the value model, not by observed digs)")
    led.add(sec, f"improvement.{r}.naive.mean_pp", fmt_ci(naive, unit="pp"), "shown as optimism only")
    if honest is None:
        return f"The model-internal gain at R = {r} m is not estimable from the result files."
    return (f"Under the value model, moving each digger at most R = {r} m raises the expected dig "
            f"probability by {fmt_ci(honest, unit='pp')} ({_ci_word(honest)}; scored by a split-half "
            f"model that shares no fitted component with the optimiser; naive in-sample "
            f"{fmt_ci(naive, unit='pp')}). This is a model-internal quantity: it is what the model "
            "believes, not an observed change in digs.")


def imitation_text(m: Mapping[str, Any], r: str, led: Ledger, sec: str) -> str:
    gmi = ev.gain_ci(m, "ghost_minus_imitation", r)
    imit = as_ci(get(m, "imitation_vs_actual.mean_pp"))
    share = ev.imitation_share(m, r)
    seed = ev.robust_stats(m, "seed", "ghost_minus_imitation", r)
    boot = ev.robust_stats(m, "video_bootstrap", "ghost_minus_imitation", r)
    led.add(sec, f"ghost_minus_imitation.{r}.mean_pp", fmt_ci(gmi, digits=2, unit="pp"),
            "reported with seed-rerun spread; 'beats imitation' only if CI > 0 AND seed range > 0")
    led.add(sec, f"robustness.seed.by_R.{r}.ghost_minus_imitation", fmt_spread(seed), "spread, not a CI")
    led.add(sec, f"ghost_minus_imitation.{r}.imitation_share_of_gain",
            NOT_ESTIMABLE if share is None else f"{100 * share:.0f}%", "quoted as share of the gain")
    if gmi is None:
        return f"The ghost-minus-imitation contrast at R = {r} m is not estimable."
    share_s = "" if share is None else f", i.e. {100 * share:.0f}% of the ghost's model-internal gain"
    text = (f"A context-only imitation of average professional positions already gains "
            f"{fmt_ci(imit, unit='pp')} over the actual positions{share_s}. The ghost beats the "
            f"imitation by {fmt_ci(gmi, digits=2, unit='pp')} on the main run")
    if seed is None:
        return text + "; whole-pipeline seed reruns are not available."
    stable = gmi.lo > 0 and seed["min"] > 0
    text += (f", but across whole-pipeline reruns with new seeds the same contrast has "
             f"{fmt_spread(seed)}")
    if boot is not None:
        text += f" and across video-bootstrap refits {fmt_spread(boot)}"
    return text + (", so the margin over imitation is stable." if stable else
                   ", so the margin over imitation is not stable: it is within run-to-run noise.")


def realised_text(m: Mapping[str, Any], r: str, led: Ledger, sec: str) -> str:
    ra = get(m, "realised_arrival", {}) or {}
    allc, ind = ev.gain_ci(m, "realised_all", r), ev.gain_ci(m, "realised_independent", r)
    n_all, n_ind = ev.gain_n(m, "realised_all", r), ev.gain_n(m, "realised_independent", r)
    led.add(sec, f"realised_arrival.by_R.{r}.all.mean_pp", fmt_ci(allc, unit="pp"),
            "always reported with the bias caveat (touched balls: label = toucher's feet)")
    led.add(sec, f"realised_arrival.by_R.{r}.independent.mean_pp", fmt_ci(ind, unit="pp"),
            "decisive check; positive conclusion only if CI lower bound > 0")
    if allc is None and ind is None:
        return "The realised-arrival check is not estimable from the result files."
    return (f"Scored instead at the ball's observed arrival point (out-of-fold kernel), the ghost "
            f"changes the dig probability by {fmt_ci(allc, unit='pp')} over all {n_all or '?'} "
            f"samples with a usable arrival ({ra.get('n_all_videos', '?')} videos; {_ci_word(allc)}). "
            "This variant is biased towards the actual positions: for touched balls the arrival "
            "label is the toucher's feet, so a defender stands on it by construction. On the "
            f"{n_ind or '?'} independent arrivals ({ra.get('n_independent_videos', '?')} videos; floor "
            "landings or arrivals not attached to a defender track) the change is "
            f"{fmt_ci(ind, unit='pp')} ({_ci_word(ind)}).")


def calibration_text(m: Mapping[str, Any], led: Ledger, sec: str) -> str:
    raw, platt = ev.calibration(m, "raw"), ev.calibration(m, "platt")
    if raw is None:
        return "Calibration of the value model is not estimable."
    auc, brier = as_ci(raw.get("auc")), as_ci(raw.get("brier"))
    base, skill = as_float(raw.get("brier_base_rate")), as_float(raw.get("brier_skill"))
    mean_p, rate = as_float(raw.get("mean_p")), as_float(raw.get("base_rate"))
    led.add(sec, "value_recalibrated.raw.brier / brier_base_rate", f"{fmt_ci(brier, 3)} vs {base}",
            "'worse than predicting the base rate' if Brier skill < 0")
    num = lambda x, d=3: NOT_ESTIMABLE if x is None else f"{x:.{d}f}"  # noqa: E731
    verdict = ("worse than always predicting the base rate" if skill is not None and skill < 0 else
               "no worse than predicting the base rate")
    weak = auc is None or auc.lo <= 0.5 or (skill is not None and skill < 0)
    text = (f"The value model itself is {'weak' if weak else 'informative'}: on observed outcomes its AUC is {fmt_ci(auc, digits=2)} "
            f"and its Brier score {fmt_ci(brier, digits=3)} against {num(base)} for the constant base "
            f"rate (Brier skill {num(skill, 2)}), i.e. {verdict}; mean V is {num(mean_p, 2)} while "
            f"{num(rate, 2)} of these balls were dug.")
    if platt is not None:
        led.add(sec, "value_recalibrated.platt", fmt_ci(as_ci(platt.get("brier")), 3), "recalibrated")
        text += (f" After cross-fold Platt recalibration the Brier score is "
                 f"{fmt_ci(as_ci(platt.get('brier')), digits=3)} (skill "
                 f"{num(as_float(platt.get('brier_skill')), 2)}) and the AUC "
                 f"{fmt_ci(as_ci(platt.get('auc')), digits=2)}"
                 + (": recalibration fixes the scale, not the ranking." if (as_ci(platt.get("auc")) or
                    as_ci({"est": 0.5, "lo": 0.5, "hi": 0.5})).lo <= 0.5 else ".")
                 + " All gains are reported on the raw model scale.")
    return text


def context_text(m: Mapping[str, Any], r: str, led: Ledger, sec: str) -> str:
    main, kde = ev.gain_ci(m, "honest", r), ev.control_ci(m, "kde_uncond", "honest", r)
    led.add(sec, f"controls.kde_uncond.by_R.{r}.honest", fmt_ci(kde, unit="pp"),
            "overlap with main -> 'the gain does not need attack context'")
    if main is None or kde is None:
        return "The context-free arrival control is not estimable."
    needs = kde.hi < main.lo
    return (f"With a context-free arrival density the model-internal gain is {fmt_ci(kde, unit='pp')} "
            f"against {fmt_ci(main, unit='pp')} on the main run, so "
            + ("part of the gain depends on knowing the attack context." if needs else
               "the gain does not need attack context: it comes from where balls land on average."))


def _moves(m: Mapping[str, Any]) -> str | None:
    mid = ev.role_move(m, "M", "dd")
    left, right = ev.role_move(m, "L", "dw"), ev.role_move(m, "R", "dw")
    bits = []
    if mid is not None and mid.excludes_zero:
        bits.append(f"move the middle-back digger {abs(mid.est):.2f} m "
                    f"{'shallower (closer to the net)' if mid.est < 0 else 'deeper'}")
    if left is not None and right is not None and left.excludes_zero and right.excludes_zero:
        if left.est > 0 > right.est:
            bits.append(f"pinch the wings towards the middle by {left.est:.2f} m (left) and "
                        f"{abs(right.est):.2f} m (right)")
        elif left.est < 0 < right.est:
            bits.append(f"spread the wings towards the sidelines by {abs(left.est):.2f} m (left) "
                        f"and {right.est:.2f} m (right)")
    return " and ".join(bits) if bits else None


def realised_supports_gain(m: Mapping[str, Any], r: str) -> bool:
    """The only condition under which the paper may say ghosts would dig more balls."""
    ind = ev.gain_ci(m, "realised_independent", r)
    return ind is not None and ind.lo > 0


def conclusion_text(m: Mapping[str, Any], r: str, led: Ledger, sec: str) -> str:
    ind = ev.gain_ci(m, "realised_independent", r)
    allc = ev.gain_ci(m, "realised_all", r)
    share = ev.imitation_share(m, r)
    shrink = as_float(get(m, ("shrinkage", r, "pooled")))
    led.add(sec, f"realised_arrival.by_R.{r}.independent (conclusion)", fmt_ci(ind, unit="pp"),
            "CI entirely > 0 -> evidence for a real gain; otherwise 'the data do not show ...'")
    led.add(sec, f"shrinkage.{r}.pooled", NOT_ESTIMABLE if shrink is None else f"{shrink:.2f}",
            "cited as similarity of ghost moves to league-average positioning")
    if ind is None:
        return ("**Conclusion.** The realised-arrival check is not estimable, so nothing in these data "
                "shows that ghost positions would dig more balls; the gain remains model-internal.")
    if realised_supports_gain(m, r):
        return (f"**Conclusion.** On independent arrivals the ghost positions raise the dig probability "
                f"at the observed arrival point by {fmt_ci(ind, unit='pp')}, with the interval above "
                "zero; this supports a real, if model-scored, positioning gain.")
    why = ("is negative" if ind.hi < 0 else "has an interval that includes zero")
    all_s = (f" (and {fmt_ci(allc, unit='pp')} on all arrivals, a variant biased towards the actual "
             "positions)" if allc is not None else "")
    text = (f"**Conclusion.** The data do not show that ghost positions would dig more balls: at the "
            f"observed arrival point the independent-arrival estimate {why}, "
            f"{fmt_ci(ind, unit='pp')}{all_s}.")
    moves = _moves(m)
    if moves:
        text += f" What the optimiser does consistently is {moves}."
    mirror = []
    if share is not None:
        mirror.append(f"the imitation baseline alone accounts for {100 * share:.0f}% of the "
                      "model-internal gain")
    if shrink is not None:
        mirror.append(f"ghost displacements correlate with the gap between the league-average role "
                      f"position and the actual one (r = {shrink:.2f})")
    if mirror:
        text += (" These moves largely mirror league-average positioning: " + "; ".join(mirror) + ".")
    return text


def sober_reading(m: Mapping[str, Any], r: str, led: Ledger, sec: str) -> list[str]:
    """Paragraphs in the required order (used verbatim at the head of section 5)."""
    return [model_internal_text(m, r, led, sec), imitation_text(m, r, led, sec),
            realised_text(m, r, led, sec), calibration_text(m, led, sec), context_text(m, r, led, sec),
            conclusion_text(m, r, led, sec)]


def naive_vs_honest(m: Mapping[str, Any], r: str) -> str:
    return compare_sentence(ev.gain_ci(m, "naive", r), ev.gain_ci(m, "honest", r),
                            "naive in-sample estimate", "split-half model-internal estimate")
