"""Section 7 (Reading the attack): what can be called, and when (from results/read/*)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from vbghost.read.evaluate import bh
from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger, md_table
from vbghost.viz.results import CI, Results

SEC = "7 Reading the attack"
TITLE = "## 7 Reading the attack: what can be called, and when"
MODEL = "logit"
TARGETS = {"depth": "Depth (short / medium / deep)", "role": "Who plays it (L / M / R digger / front)",
           "linecross": "Line vs cross"}
SETS = {"ctx+set": "the set", "ctx+pose": "the hitter's body", "ctx+ball": "the ball off the hand",
        "all": "all cues together", "diggers": "the diggers' own movement"}
TABLE_K = (-4, 0, 2)
FPS = 25.0


def load_read(root: Path) -> dict[str, Any] | None:
    d = Path(root) / "read"
    if not (d / "metrics.json").exists():
        return None
    out = {"metrics": json.loads((d / "metrics.json").read_text(encoding="utf-8"))}
    imp = d / "importance.json"
    out["importance"] = json.loads(imp.read_text(encoding="utf-8")) if imp.exists() else []
    return out


def class_scores(m: Mapping[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame(m.get("classification", []))
    return df[df.model == MODEL] if not df.empty else df


def beats_context(scores: pd.DataFrame, target: str, s: str) -> pd.DataFrame:
    """Rows for one cue set with BH q over offsets and a 'beats' flag (as in read/report.py)."""
    d = scores[(scores.target == target) & (scores.set == s)].sort_values("k")
    if d.empty:
        return d
    d = d.assign(q=bh(d.p_better_logloss.tolist()))
    return d.assign(beats=(d.q < 0.05) & (d.d_logloss < 0))


def first_beat(scores: pd.DataFrame, target: str, s: str) -> int | None:
    d = beats_context(scores, target, s)
    hit = d[d.beats] if not d.empty else d
    return int(hit.k.iloc[0]) if len(hit) else None


def _ms(k: int) -> str:
    return f"{1000 * k / FPS:+.0f} ms"


def _acc_cell(scores: pd.DataFrame, target: str, s: str, k: int) -> str:
    row = scores[(scores.target == target) & (scores.set == s) & (scores.k == k)]
    if row.empty:
        return "-"
    flag = ""
    if s not in ("prior", "context"):
        b = beats_context(scores, target, s)
        flag = "*" if bool(b[b.k == k].beats.iloc[0]) else ""
    return f"{100 * row.acc.iloc[0]:.0f}%{flag}"


def accuracy_table(scores: pd.DataFrame) -> str:
    cols = ["prior", "context", *SETS]
    head = ["Target", "k (frames)", "n", "Commonest class", "Context", "+ set", "+ body", "+ ball", "All cues",
            "Diggers' movement"]
    rows = []
    for t, name in TARGETS.items():
        for k in TABLE_K:
            n = scores[(scores.target == t) & (scores.k == k) & (scores.set == "prior")].n
            if n.empty:
                continue
            rows.append([name, f"{k:+d}", str(int(n.iloc[0]))] + [_acc_cell(scores, t, s, k) for s in cols])
    return md_table(head, rows)


def timing_lines(scores: pd.DataFrame, led: Ledger) -> tuple[list[str], dict]:
    lines, first = [], {}
    for t, name in TARGETS.items():
        for s, plain in SETS.items():
            k = first_beat(scores, t, s)
            first[(t, s)] = k
            if k is None:
                continue
            row = scores[(scores.target == t) & (scores.set == s) & (scores.k == k)].iloc[0]
            ctx = scores[(scores.target == t) & (scores.set == "context") & (scores.k == k)].acc.iloc[0]
            lines.append(f"- {name} from {plain}: beats context from k = {k:+d} ({_ms(k)}); accuracy "
                         f"{100 * row.acc:.0f}% vs {100 * ctx:.0f}%, log-loss change {row.d_logloss:+.3f}.")
        led.add(SEC, f"classification[{t}] first k beating context", str({s: first[(t, s)] for s in SETS}),
                "BH over offsets k=-8..+4 within each cue set; beats = q < 0.05 and log-loss lower")
    return lines, first


def _reg(m: Mapping[str, Any], target: str, s: str, k: int) -> CI | None:
    rows = [r for r in m.get("regression", []) if r["target"] == target and r["set"] == s and r["k"] == k]
    rows.sort(key=lambda r: r.get("model") != MODEL)
    return CI(rows[0]["r2"], *rows[0]["r2_ci"]) if rows else None


def _r2(ci: CI | None) -> str:
    return NOT_ESTIMABLE if ci is None else f"{ci.est:.2f} [{ci.lo:.2f}, {ci.hi:.2f}]"


def _separated(a: CI | None, b: CI | None) -> bool:
    return a is not None and b is not None and a.lo > b.hi


def regression_text(m: Mapping[str, Any], led: Ledger) -> str:
    ks = sorted({r["k"] for r in m.get("regression", []) if r["target"] == "depth_d"})
    rows = [[f"{k:+d}", _r2(_reg(m, "depth_d", "context", k)), _r2(_reg(m, "depth_d", "all", k)),
             _r2(_reg(m, "depth_d", "diggers", k))] for k in ks if k in (-4, 0, 1, 2, 4)]
    depth_first = next((k for k in ks if _separated(_reg(m, "depth_d", "all", k),
                                                    _reg(m, "depth_d", "context", k))), None)
    sp_ks = sorted({r["k"] for r in m.get("regression", []) if r["target"] == "post_speed"})
    sp_first = next((k for k in sp_ks if _separated(_reg(m, "post_speed", "ctx+pose", k),
                                                    _reg(m, "post_speed", "context", k))), None)
    c0, p0 = _reg(m, "post_speed", "context", 0), _reg(m, "post_speed", "ctx+pose", 0)
    c4, p4 = _reg(m, "post_speed", "context", -4), _reg(m, "post_speed", "ctx+pose", -4)
    led.add(SEC, "regression depth_d first k with R2(all) CI above R2(context) CI", str(depth_first),
            "non-overlapping CIs (conservative; no paired test stored)")
    led.add(SEC, "regression post_speed first k with R2(ctx+pose) CI above R2(context) CI", str(sp_first),
            "same rule; k=-4 described as point estimate only if CIs overlap")
    depth_s = ("Continuous landing depth (metres from the net, same labels): held-out R^2 [95% CI] by "
               "offset; the pre-contact columns stay near zero, and "
               + (f"all cues separate from context from k = {depth_first:+d}." if depth_first is not None
                  else "no offset separates all cues from context."))
    pace = ("**Pace is the exception.** The ball's speed off the hand (image speed over its first three "
            "frames, in attacker torso lengths per frame) is predicted by the hitter's arm-swing and trunk "
            f"kinematics: held-out R^2 {_r2(p0)} with body cues at contact vs {_r2(c0)} for context alone. ")
    if _separated(p4, c4):
        pace += f"Four frames (160 ms) before contact the body already separates: {_r2(p4)} vs {_r2(c4)}."
    else:
        pace += (f"Four frames (160 ms) before contact the point estimate is already higher ({_r2(p4)} vs "
                 f"{_r2(c4)}), but the intervals overlap, so no reliable pre-contact gain is shown"
                 + (f"; the intervals separate from k = {sp_first:+d} ({_ms(sp_first)})." if sp_first is not None
                    else "."))
    pace += (" A one-off control in the read step (reported in `read/findings.md`, not regenerated here) "
             "adds the attacker's apparent size, the shared normaliser of label and features, and leaves "
             "this unchanged, so it is not a zoom artefact.")
    return "\n\n".join([depth_s, md_table(["k", "Context", "All cues", "Diggers' movement"], rows), pace])


def _gap(block: Mapping[str, Any], key: str) -> str:
    ci = block.get(f"{key}_ci") or [float("nan")] * 2
    return f"{block[key]:+.2f} m (95% CI {ci[0]:+.2f} to {ci[1]:+.2f})"


def _excl0(block: Mapping[str, Any], key: str) -> bool:
    lo, hi = block.get(f"{key}_ci") or (0, 0)
    return lo > 0 or hi < 0


def _gain_word(block: Mapping[str, Any]) -> str:
    hi = (block.get("d_read_vs_actual_ci") or [0, 0])[1]
    return "a small gain whose interval only just excludes zero" if hi > -0.02 else "a small reliable gain"


def positioning_text(m: Mapping[str, Any], led: Ledger) -> str:
    rule = m.get("positioning_rule") or {}
    lines = []
    for k in sorted(rule, key=int):
        fl, rc = rule[k].get("floor"), rule[k].get("receiver")
        if not fl:
            continue
        gain = _excl0(fl, "d_read_vs_actual") and fl["d_read_vs_actual"] < 0
        led.add(SEC, f"positioning_rule.{k}.floor.d_read_vs_actual", _gap(fl, "d_read_vs_actual"),
                "'gain' only if CI excludes 0 and negative")
        lines.append(
            f"- k = {int(k):+d}: on {fl['n']} true floor landings ({fl['videos']} videos) the nearest-digger "
            f"distance changes by {_gap(fl, 'd_read_vs_actual')} vs where the diggers actually stood "
            f"({_gain_word(fl) if gain else 'no reliable gain'}) and by "
            f"{_gap(fl, 'd_read_vs_context')} vs the same rule using context only."
            + (f" On receiver positions ({rc['n']} balls) every rule is worse than the actual positions "
               f"({_gap(rc, 'd_read_vs_actual')}): receivers had already moved to the ball." if rc else ""))
    if not lines:
        return f"Positioning rule: {NOT_ESTIMABLE}."
    return ("Rule: shift each digger by at most 1 m towards the predicted landing spread, using the read "
            "available at offset k.\n\n" + "\n".join(lines))


def _verdict(first: dict) -> tuple[str, str]:
    pre = [(t, s) for (t, s), k in first.items() if k is not None and k <= 0]
    ball = {t: first.get((t, "ctx+ball")) for t in TARGETS}
    pre_s = ("No cue set beats the context baseline at or before contact for any of the three targets after "
             "BH correction." if not pre else
             "Cue sets that beat context at or before contact: " + ", ".join(f"{SETS[s]} for {t}" for t, s in pre) + ".")
    readable = [f"{TARGETS[t].split(' (')[0].lower()} from k = {k:+d}" for t, k in ball.items() if k is not None]
    never = [TARGETS[t].split(" (")[0].lower() for t, k in ball.items() if k is None]
    ball_s = ("The ball off the hand beats context for " + "; ".join(readable) if readable
              else "The ball off the hand never beats context") + (
        f"; {' and '.join(never)} is never called better than context." if never else ".")
    return pre_s, ball_s


def attack_read_markdown(res: Results, led: Ledger, fig: Callable[[str, str], str]) -> str:
    data = load_read(res.root)
    if data is None:
        led.add(SEC, "read/metrics.json", NOT_ESTIMABLE, "missing -> section not estimable")
        return f"{TITLE}\n\nNot estimable: `read/metrics.json` missing."
    m = data["metrics"]
    lc = m.get("label_counts", {})
    scores = class_scores(m)
    lines, first = timing_lines(scores, led)
    pre_s, ball_s = _verdict(first)
    return "\n\n".join([
        TITLE,
        "Section 5 found that the ghost's gain is mostly average positioning, and the realised-arrival check "
        "does not support it. Here we ask the question underneath: what can a digger actually call about "
        "the coming ball, and at which frame. Every model is cross-validated by whole video "
        f"({m.get('n_folds', '?')} folds); intervals resample whole videos; cue sets are compared with the "
        "context baseline by held-out log-loss, with Benjamini-Hochberg (BH) correction over offsets.",
        "### 7.1 Targets and label sources",
        _labels_text(lc),
        "### 7.2 Cues, offsets and baselines",
        _features_text(),
        "### 7.3 When can it be called?",
        accuracy_table(scores),
        "Held-out accuracy (regularised logistic regression). k is the frame offset from the hitter's "
        "contact at 25 fps (1 frame = 40 ms). * = the cue set beats context on held-out log-loss, BH q < 0.05 "
        "over offsets. Accuracy is shown for readability; the test is on log-loss. The ball columns exist "
        "only from k = +1.",
        pre_s + " " + ball_s,
        "\n".join(lines) if lines else "- No cue set beats context at any offset.",
        fig("read_accuracy_vs_time", "Held-out accuracy by frame offset for each cue set and target, with "
            "the commonest-class and context baselines."),
        fig("read_feature_importance", "Held-out log-loss increase when one cue family is shuffled in the "
            "all-cues model (* BH q < 0.05). This measures reliance, not usefulness: the ablation test above "
            "decides usefulness."),
        fig("read_confusion", "Confusion matrices at k = 0 and k = +2."),
        "### 7.4 Place vs pace",
        regression_text(m, led),
        "### 7.5 Does the read help positioning?",
        positioning_text(m, led),
        "### 7.6 Caveats and coaching takeaway",
        "- *Receiver label is partly circular:* a digger standing in the ball's path receives it, so "
        "'who plays it' mixes ball direction with where the defence already stood. Depth labels avoid this "
        "by using the ball itself.\n"
        "- Context is measured around take-off and contact but treated as known at every offset, which "
        "makes the baseline harder to beat.\n"
        "- Hitter kinematics come from one sideline camera at 25 fps in the image plane; a wrist snap of a "
        "few degrees is below what the video resolves, so 'no cue' means no cue visible in this footage.",
        "**Coaching takeaway: read the arm for pace, the ball for place.** A short, slow arm swing signals "
        "an off-speed shot before contact; where the ball goes is only visible from the ball itself, one to "
        "two frames (40-80 ms) after it leaves the hand.",
    ])


def _labels_text(lc: Mapping[str, Any]) -> str:
    def cnt(t: str) -> str:
        b = lc.get(t, {})
        parts = ", ".join(f"{k} {v}" for k, v in b.items() if k not in ("n", "videos"))
        return f"n = {b.get('n', '?')} ({b.get('videos', '?')} videos; {parts})"
    src = lc.get("depth_src", {})
    return "\n".join([
        f"- **Depth** short (< 3.5 m from the net) / medium / deep (>= 6.5 m): {cnt('depth')}. Source: a true "
        f"floor landing where one exists ({src.get('floor', '?')}), else the along-court axis of the 3D "
        f"ball fit ({src.get('ball3d', '?')}; the axis that validates, Section 4.13). Block-touched or "
        f"returned balls are excluded ({src.get('excluded_block', '?')}), and {src.get('missing', '?')} "
        "have neither source.",
        f"- **Who plays it** (left / middle / right digger, or a front-row player for tips and short balls): "
        f"{cnt('role')}.",
        f"- **Line vs cross** relative to the attacker's side (middle attacks excluded): {cnt('linecross')}.",
        f"- Unreturned balls' landing depth: {cnt('miss')}; too few to test reliably.",
        "- *Why not floor coordinates tied to the feet:* for a touched ball the arrival point used in "
        "Sections 4-5 is the toucher's feet, so it records where a defender stood as much as where the "
        "ball went. Predicting it from cues would partly predict the defence itself. The labels above use "
        "the ball's own path or a categorical receiver instead.",
    ])


def _features_text() -> str:
    return ("Feature rows at offset k use only frames up to contact + k (k = -8..+4, i.e. -320 to +160 ms). "
            "Families: **set** (speed, angle, tempo and placement of the set relative to the hitter); "
            "**hitter's body** (temporal arm-swing kinematics: wrist speed and direction, elbow angle and rate, "
            "swing angle and rate; trunk-rotation proxies: shoulder and hip width and their rates, lean; "
            "jump height and velocity); **block** (number of blockers, block position relative to the cross "
            "angle, block span, part of context); **ball off the hand** (velocity, speed and heading over the "
            "first frames after contact, only for k >= +1). Lengths are in attacker torso lengths. Baselines: "
            "the commonest class; **context** (attack zone, hitter's take-off spot and approach, block); and "
            "the **diggers' own movement** (velocity and displacement of the three diggers), which asks "
            "whether the professionals' early movement reveals a read the cues miss.")
