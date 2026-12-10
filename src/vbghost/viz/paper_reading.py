"""Section 6 (What diggers can read): cues, timing and readiness as coaching takeaways."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from vbghost.viz.fig_stats import CUE_NAMES, cue_rows
from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger, fmt_ci, md_table
from vbghost.viz.results import CI, Results, as_ci, as_float, get, skipped_reason

SEC = "6 What diggers can read"
TARGET_WORDS = {"cross_m": ("further cross-court", "further down the line", "cross-court position"),
                "arr_d": ("deeper", "shorter (closer to the net)", "depth")}
READY_NAMES = {"speed": "digger speed at contact", "crouch": "crouch ratio", "knee_ang": "knee angle",
               "stance_w": "stance width", "wrist_rel_hip": "hand height", "hands_apart": "hands apart",
               "toward": "moving towards the ball", "dist": "distance to the ball",
               "flight": "ball flight time", "req_speed": "required speed"}
FPS_LO, FPS_HI = 25.0, 30.0


def _step(step: Any, unit: str) -> str:
    try:
        return f"{float(step):g} {unit}".strip()
    except (TypeError, ValueError):
        return f"one step ({unit})"


def _q(q: Any) -> str:
    if not isinstance(q, (int, float)):
        return "q n/a"
    return "q < 0.001" if q < 0.001 else f"q = {q:.3g}"


def _cue_lead(name: str, step: Any, unit: str) -> str:
    """'when the X increases by 1 m' or, for binary cues (unit 'a vs b'), 'for a X (a vs b)'."""
    if " vs " in unit:
        return f"for a {name} ({unit})"
    return f"when the {name} increases by {_step(step, unit)}"


def cue_takeaways(target: str, block: Mapping[str, Any] | None, led: Ledger) -> str:
    pos, neg, what = TARGET_WORDS[target]
    reason = skipped_reason(block)
    if reason:
        led.add(SEC, f"cues.targets.{target}", NOT_ESTIMABLE, "skipped -> explicit not-estimable note")
        return f"*Ball {what}:* not estimable ({reason})."
    tab = cue_rows(block)
    tested = tab[tab["label"] != "control"]
    lines, none_names = [], []
    for r in tested.sort_values(["label", "q_bh"]).itertuples():
        if r.label in ("robust", "suggestive") and (r.lo > 0 or r.hi < 0):
            direction = pos if r.est > 0 else neg
            lines.append(f"- **{r.label}**: {_cue_lead(r.name, r.step, r.unit)}, the "
                         f"ball lands {abs(r.est):.2f} m {direction} "
                         f"(95% CI {r.lo:+.2f} to {r.hi:+.2f} m; {_q(r.q_bh)}).")
        else:
            none_names.append(r.name)
    led.add(SEC, f"cues.targets.{target}.coefficients[]", f"{len(lines)} flagged",
            "listed only if label robust/suggestive AND CI excludes 0; others -> 'no reliable effect'")
    r2 = get(block, "heldout_r2", {}) or {}
    gain = as_ci(get(block, "mse_gain_over_context"))
    led.add(SEC, f"cues.targets.{target}.mse_gain_over_context", fmt_ci(gain, 3),
            "'cues add information' only if CI excludes 0")
    head = (f"*Ball {what}* (n = {get(block, 'n', '?')} attacks, {get(block, 'n_vid', '?')} videos; "
            f"held-out R^2 full ridge {as_float(r2.get('ridge_full')) or float('nan'):.2f} vs. context only "
            f"{as_float(r2.get('ridge_context')) or float('nan'):.2f}; MSE gain over context "
            f"{fmt_ci(gain, 3)}"
            + (", i.e. the cues add reliable information)." if gain and gain.lo > 0 else
               ", i.e. no reliable information beyond context).") )
    body = lines or ["- No cue has a reliable effect."]
    if none_names:
        body.append("- No reliable effect: " + ", ".join(none_names) + ".")
    return "\n".join([head, ""] + body)


def family_table(cues: Mapping[str, Any] | None) -> str:
    rows = []
    for target in ("cross_m", "arr_d"):
        fam = get(cues, ("targets", target, "family_importance"))
        if not isinstance(fam, Mapping):
            continue
        for name, v in fam.items():
            rows.append([TARGET_WORDS[target][2], name, fmt_ci(as_ci(v), 3), str(v.get("label", "-"))])
    if not rows:
        return "Cue-family importance: not estimable."
    return md_table(["Target", "Cue family", "Held-out MSE gain when added (95% CI)", "Label"], rows)


def timing_text(timing: Mapping[str, Any] | None, led: Ledger) -> str:
    if timing is None:
        return "Timing analysis: not estimable (timing.json missing)."
    early = get(timing, "information.earliest_offset", {}) or {}
    lines = []
    for target, fams in early.items():
        if target not in TARGET_WORDS:
            continue
        for fam, off in (fams or {}).items():
            if off is None:
                lines.append(f"- {fam} cues about the ball's {TARGET_WORDS[target][2]}: never reliably beat "
                             "the context-only baseline in the window -10..+3 frames.")
            else:
                ms_lo, ms_hi = 1000 * off / FPS_HI, 1000 * off / FPS_LO
                lines.append(f"- {fam} cues about the ball's {TARGET_WORDS[target][2]}: informative from "
                             f"frame {off:+d} relative to contact (about {min(ms_lo, ms_hi):+.0f} to "
                             f"{max(ms_lo, ms_hi):+.0f} ms at 25-30 fps).")
    led.add(SEC, "timing.information.earliest_offset", "per target/family",
            "null -> 'never reliably beat the baseline'; else frame offset + ms range at 25-30 fps")
    onset = get(timing, "diggers.onset")
    if isinstance(onset, Mapping) and "median_offset" in onset:
        q = onset.get("quartiles") or [None, None]
        lines.append(f"- Diggers: {onset.get('n_moved', '?')}/{onset.get('n_diggers', '?')} exceed "
                     f"{get(timing, 'diggers.move_threshold_m_per_frame', '?')} m/frame; median movement "
                     f"onset {onset['median_offset']:+.0f} frames (IQR {q[0]} to {q[1]}).")
        led.add(SEC, "timing.diggers.onset", f"median {onset['median_offset']}", "descriptive only")
    else:
        lines.append("- Digger movement onset: not estimable.")
    return "\n".join(lines) if lines else "Timing analysis: not estimable."


def _or_ci(o: Mapping[str, Any]) -> CI | None:
    return as_ci({"est": o.get("or_per_step"), "lo": o.get("or_lo"), "hi": o.get("or_hi")})


def readiness_text(ready: Mapping[str, Any] | None, led: Ledger) -> str:
    if ready is None:
        return "Readiness analysis: not estimable (readiness.json missing)."
    out = []
    for key, title in (("per_digger", "Per digger"), ("nearest_digger", "Nearest digger only")):
        block = ready.get(key)
        reason = skipped_reason(block)
        if reason:
            out.append(f"*{title}:* not estimable ({reason}).")
            continue
        flagged, none = [], []
        for o in block.get("odds_ratios", []) or []:
            if o.get("role") == "control":
                continue
            ci = _or_ci(o)
            name = READY_NAMES.get(o.get("variable"), o.get("variable"))
            if ci and o.get("label") in ("robust", "suggestive") and ci.excludes(1.0):
                verb = "raises" if ci.est > 1 else "lowers"
                flagged.append(f"- **{o['label']}**: {name} +{_step(o.get('step'), o.get('unit', ''))} "
                               f"{verb} the odds of a successful dig by a factor of {ci.est:.2f} "
                               f"(95% CI {ci.lo:.2f} to {ci.hi:.2f}; {_q(o.get('q_bh'))}).")
            else:
                none.append(name)
        auc = block.get("auc", {}) or {}
        gain = as_ci(block.get("logloss_gain_over_controls"))
        led.add(SEC, f"readiness.{key}.odds_ratios[]", f"{len(flagged)} flagged",
                "listed only if label robust/suggestive AND OR CI excludes 1")
        led.add(SEC, f"readiness.{key}.logloss_gain_over_controls", fmt_ci(gain, 3),
                "'posture adds information' only if CI lower bound > 0")
        head = (f"*{title}* (n = {block.get('n', '?')}, {block.get('n_vid', '?')} videos; AUC controls only "
                f"{as_float(auc.get('controls_only')) or float('nan'):.2f}, with posture "
                f"{as_float(auc.get('logistic')) or float('nan'):.2f}; log-loss gain over controls "
                f"{fmt_ci(gain, 3)}"
                + (", a reliable gain)." if gain and gain.lo > 0 else ", no reliable gain).") )
        body = flagged or ["- No posture variable has a reliable association with dig success."]
        if none:
            body.append("- No reliable effect: " + ", ".join(none) + ".")
        out.append("\n".join([head, ""] + body))
    return "\n\n".join(out)


def _cue_fig(cues: Mapping[str, Any] | None, fig: Callable[[str, str], str]) -> str:
    """Forest plot only when at least one target was estimated."""
    if all(skipped_reason(get(cues, ("targets", t))) for t in ("cross_m", "arr_d")):
        return ""
    return fig("cue_forest", "Effect of each pre-contact cue on where the ball arrives (per stated "
               "step), 95% CI, coloured by evidence label; context controls in blue-grey.")


def reading_markdown(res: Results, led: Ledger, fig: Callable[[str, str], str]) -> str:
    cues = res.cues
    cue_parts = ([cue_takeaways(t, get(cues, ("targets", t)), led) for t in ("cross_m", "arr_d")]
                 if cues is not None else ["Cue analysis: not estimable (cues.json missing)."])
    two_d = get(cues, "two_d")
    red = as_ci(get(two_d, "reduction_m"))
    two_d_s = (f"Combined 2D arrival error drops by {fmt_ci(red, 2, 'm')} when cues are added to context."
               if red else f"Combined 2D arrival error: not estimable ({skipped_reason(two_d) or 'missing'}).")
    return "\n\n".join([
        "## 6 What diggers can read",
        "Labels: **robust** = Benjamini-Hochberg q < 0.05 and CI excludes 0; **suggestive** = raw "
        "p < 0.10; otherwise *no reliable effect*. Effects are associations, estimated with whole-video "
        "resampling; they are not causal.",
        "### 6.1 Attacker, setter and ball cues", *cue_parts, two_d_s, family_table(cues),
        _cue_fig(cues, fig),
        "### 6.2 When does the information appear?", timing_text(res.timing, led),
        fig("analysis_information_vs_time", "Information gain over context by frame offset (from the "
            "analysis step)."),
        fig("analysis_digger_movement_onset", "Digger movement onset relative to contact (from the "
            "analysis step)."),
        "### 6.3 Digger readiness", readiness_text(res.readiness, led),
        fig("analysis_readiness_odds_ratios", "Readiness odds ratios (from the analysis step)."),
    ])
