"""Plain-language findings.md built from the cue / timing / readiness result dicts."""
from __future__ import annotations

from typing import Any

from vbghost.analysis.features import CONTEXT

CUE_TEXT = {
    "att_shoulder_ang_o": "shoulder line rotated towards cross-court",
    "att_sh_hip_twist_o": "shoulder-hip twist towards cross-court",
    "att_torso_lean_o": "torso lean towards cross-court",
    "att_arm_elbow_ang": "straighter hitting elbow", "att_arm_abduction": "hitting arm raised wider",
    "att_arm_right": "right-handed hit (vs left)", "att_vd": "faster approach towards the net",
    "att_vw_o": "approach drifting towards cross-court", "att_reach_rel": "higher contact point",
    "set_vx_o": "faster set along the net direction", "set_vy": "set travelling up/down in image",
    "set_dw_o": "set travelling towards cross-court", "n_block": "one more blocker",
    "block_rel_w_o": "block shifted towards the cross-court side", "block_span": "wider block",
}
TARGET_TEXT = {"cross_m": "more cross-court", "arr_d": "deeper"}
RANK = {"robust": 0, "suggestive": 1, "none": 2}
CAVEATS = [
    "Poses come from a single sideline camera: every angle is an image-plane projection. "
    "Rotation towards/away from the camera is foreshortened, so angle effects are "
    "direction-of-effect evidence, not calibrated biomechanics.",
    "About 1,000 noisy rows from ~55 videos; CIs resample whole videos. Labels: robust = "
    "Benjamini-Hochberg q < 0.05 and CI excludes 0; suggestive = raw p < 0.10; none otherwise.",
    "Associations, not causes: e.g. a digger moving towards the ball partly reflects a good read.",
    "Arrival points are the toucher's feet or the ball's floor projection; tracking, homography "
    "and contact-frame errors attenuate effects towards zero.",
]


def _cue_lines(cues: dict[str, Any]) -> list[tuple[int, float, str]]:
    out = []
    for t, v in cues.get("targets", {}).items():
        for r in v.get("coefficients", []):
            if r["cue"] in CONTEXT or r.get("label", "none") == "none":
                continue
            e = r["effect_per_step_m"]
            txt = (f"**{r['label']}** - {CUE_TEXT.get(r['cue'], r['cue'])} "
                   f"(+{r['step']:g} {r['unit']}): attack lands {e['value']:+.2f} m "
                   f"{TARGET_TEXT.get(t, t)} (95% CI {e['lo']:+.2f} to {e['hi']:+.2f}; "
                   f"n={e['n']}, {e['n_vid']} videos, q={r.get('q_bh')}).")
            out.append((RANK[r["label"]], e["p"] or 1.0, txt))
    return out


def _ready_lines(ready: dict[str, Any]) -> list[tuple[int, float, str]]:
    out = []
    for v in ("nearest_digger", "per_digger"):
        for r in ready.get(v, {}).get("odds_ratios", []):
            if r["role"] != "state" or r.get("label", "none") == "none":
                continue
            txt = (f"**{r['label']}** - readiness ({v.replace('_', ' ')}): {r['variable']} "
                   f"+{r['step']:g} {r['unit']} -> odds of a dig x{r['or_per_step']:.2f} "
                   f"(95% CI {r['or_lo']:.2f}-{r['or_hi']:.2f}; distance and flight time "
                   f"held fixed; q={r.get('q_bh')}).")
            out.append((RANK[r["label"]], r["p"] or 1.0, txt))
    return out


def _timing_lines(timing: dict[str, Any] | None) -> list[str]:
    if not timing:
        return ["Timing analysis not run (no sequences file)."]
    lines = []
    for t, fams in timing["information"]["earliest_offset"].items():
        for f, e in fams.items():
            when = "never beats the context-only baseline" if e is None else (
                f"first beats the context-only baseline at offset {e:+d} frames")
            lines.append(f"- {f} cues about {TARGET_TEXT.get(t, t).replace('more ', '')} "
                         f"position: {when}.")
    dg = timing.get("diggers", {})
    if "onset" in dg:
        on = dg["onset"]
        lines.append(f"- Diggers: {on['n_moved']}/{on['n_diggers']} exceed "
                     f"{dg['move_threshold_m_per_frame']} m/frame; median onset "
                     f"{on['median_offset']} frames (IQR {on['quartiles']}).")
        fc = dg.get("first_correct_offset")
        lines.append("- Movers head towards the eventual arrival point more often than the "
                     f"same-video chance baseline from offset {fc:+d}." if fc is not None else
                     "- No offset where movers beat the same-video chance baseline robustly.")
    return lines


def _coaching(cues: dict[str, Any], ready: dict[str, Any]) -> list[str]:
    tips = []
    for t, v in cues.get("targets", {}).items():
        for r in v.get("coefficients", []):
            if r.get("label") == "robust" and r["cue"] not in CONTEXT:
                e = r["effect_per_step_m"]["value"]
                way = TARGET_TEXT[t] if e > 0 else {"cross_m": "more down the line",
                                                    "arr_d": "shorter"}[t]
                tips.append(f"Watch the {CUE_TEXT.get(r['cue'], r['cue'])}: it means the ball "
                            f"goes {way} ({abs(e):.2f} m per {r['step']:g} {r['unit']}).")
    for v in ("nearest_digger",):
        for r in ready.get(v, {}).get("odds_ratios", []):
            if r.get("label") == "robust" and r["role"] == "state":
                better = "higher" if (r["or_per_step"] or 1) > 1 else "lower"
                tips.append(f"Readiness: a {better} '{r['variable']}' at contact goes with "
                            f"more digs (OR {r['or_per_step']:.2f} per {r['step']:g} {r['unit']}).")
    return tips or ["No cue reached robust evidence; treat everything below as exploratory."]


def findings_markdown(cues: dict[str, Any], timing: dict[str, Any] | None,
                      ready: dict[str, Any], source: str, figures: list[str]) -> str:
    ranked = sorted(_cue_lines(cues) + _ready_lines(ready), key=lambda x: (x[0], x[1]))
    nt = cues.get("n_tests", {})
    md = [f"# What tells a digger where and when to move ({source})", "",
          "## Coaching takeaways (robust evidence only)", ""]
    md += [f"{i}. {t}" for i, t in enumerate(_coaching(cues, ready), 1)]
    md += ["", "## All flagged findings, ranked by evidence", ""]
    md += [f"- {t}" for _, _, t in ranked] or ["- none"]
    md += ["", f"Tested: {nt.get('cue_coefficients', 0)} cue x target effects, "
           f"{nt.get('family_importance', 0)} family importances, "
           f"{(timing or {}).get('information', {}).get('n_tests', 0)} timing points, "
           f"{ready.get('n_tests', 0)} readiness odds ratios (BH within each set).", "",
           "## When does the information appear?", ""] + _timing_lines(timing)
    md += ["", "## Model skill (held-out, grouped by video)", ""]
    for t, v in cues.get("targets", {}).items():
        if "heldout_r2" in v:
            md.append(f"- {t}: R2 {v['heldout_r2']} (n={v['n']}, {v['n_vid']} videos); "
                      f"skipped cues: {v['cues_skipped'] or 'none'}")
    if "reduction_m" in cues.get("two_d", {}):
        r = cues["two_d"]["reduction_m"]
        md.append(f"- 2-D arrival error reduced by {r['value']:.2f} m vs context only "
                  f"(95% CI {r['lo']:.2f}-{r['hi']:.2f}).")
    md += ["", "## Caveats", ""] + [f"- {c}" for c in CAVEATS]
    md += ["", "## Figures", ""] + [f"- `{f}`" for f in figures if f.endswith(".png")]
    return "\n".join(md) + "\n"
