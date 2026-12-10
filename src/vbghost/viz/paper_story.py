"""Value-conditional storyline sentences for the abstract, introduction and conclusion.

Storyline: (1) pipeline; (2) a value-optimised ghost that is mostly average positioning and is
not supported by realised arrivals; (3) arrival position is not predictable pre-contact from
this camera, and feet-tied labels are circular; (4) place is readable only from the ball after
contact, pace from the arm before it; (5) hindsight gaps bound what positioning could save.
"""
from __future__ import annotations

from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger
from vbghost.viz.paper_attack import (SETS, TARGETS, _reg, _separated, class_scores, first_beat,
                                      load_read)
from vbghost.viz.paper_hindsight import hindsight_summaries, summary_sentence
from vbghost.viz.results import Results

SEC = "Abstract / Introduction / Conclusion (storyline)"


def _read_facts(res: Results) -> dict | None:
    data = load_read(res.root)
    if data is None:
        return None
    m = data["metrics"]
    scores = class_scores(m)
    first = {(t, s): first_beat(scores, t, s) for t in TARGETS for s in SETS}
    pre = [(t, s) for (t, s), k in first.items() if k is not None and k <= 0]
    ball = {t: first[(t, "ctx+ball")] for t in TARGETS}
    p0, c0 = _reg(m, "post_speed", "ctx+pose", 0), _reg(m, "post_speed", "context", 0)
    d2 = _reg(m, "depth_d", "all", 2)
    return {"pre": pre, "ball": ball, "pace0": (p0, c0), "pace_ok": _separated(p0, c0), "depth2": d2}


def _read_sentence(f: dict | None) -> str:
    if f is None:
        return f"The read analysis is {NOT_ESTIMABLE} (read/metrics.json missing)."
    pre = ("no attacker, setter, block or digger-movement cue set beats a context baseline (zone, hitter's "
           "spot, block) at or before contact after multiple-testing correction"
           if not f["pre"] else "some cue sets beat context before contact (" + ", ".join(
               f"{SETS[s]} for {t}" for t, s in f["pre"]) + ")")
    ball = [f"{TARGETS[t].split(' (')[0].lower()} from {k:+d} frame{'s' if abs(k) != 1 else ''}"
            for t, k in f["ball"].items() if k is not None]
    never = [TARGETS[t].split(" (")[0].lower() for t, k in f["ball"].items() if k is None]
    s = (f"Reading the attack with temporal kinematics and an offset sweep (-8..+4 frames at 25 fps), {pre}. "
         + ("The ball's first frames after contact do: " + "; ".join(ball) if ball else
            "Even the ball's first frames after contact do not")
         + (f"; {' and '.join(never)} is never called better than context" if never else "") + ".")
    d2 = f["depth2"]
    if d2 is not None:
        s += f" Continuous landing depth reaches held-out R^2 {d2.est:.2f} two frames after contact."
    p0, c0 = f["pace0"]
    if f["pace_ok"]:
        s += (f" The one body cue that carries information is pace: arm-swing kinematics predict the ball's "
              f"speed off the hand (R^2 {p0.est:.2f} vs {c0.est:.2f} for context at contact).")
    else:
        s += " No body cue reliably predicts the ball's speed either."
    return s


def _hind_sentence(res: Results) -> str:
    full = hindsight_summaries(res)[0]
    return ("In hindsight, " + summary_sentence(full) + "; this uses the outcome and bounds what positioning "
            "could save rather than predicting it.") if full else f"Hindsight gaps: {NOT_ESTIMABLE}."


ROOT_CAUSE = ("The root cause is that, from a single sideline broadcast camera, where the ball arrives is "
              "not predictable before contact, and the arrival labels used for the ghost are tied to the "
              "toucher's feet and hence partly to where the defence already stood.")


def story_values(res: Results, led: Ledger) -> dict[str, str]:
    f = _read_facts(res)
    read_s, hind_s = _read_sentence(f), _hind_sentence(res)
    led.add(SEC, "read verdict (pre-contact / ball first k / pace)", read_s[:80] + "...",
            "conditional on BH-corrected cue-vs-context tests and non-overlapping R^2 CIs (paper_story.py)")
    led.add(SEC, "hindsight summary", hind_s[:80] + "...", "descriptive; always labelled hindsight")
    return {"story_read": read_s, "story_hindsight": hind_s, "story_root_cause": ROOT_CAUSE}


def conclusion_markdown(values: dict[str, str]) -> str:
    return "\n\n".join([
        "## 10 Conclusion",
        "A broadcast-only pipeline (court calibration, pose, roles, an arrival model and a reach kernel) is "
        "enough to pose the ghost-defender question for volleyball back-row defence, but not to answer it "
        "in the optimiser's favour. " + values["abstract_gain"] + " " + values["abstract_imitation"] + " " + values["abstract_realised"],
        values["story_root_cause"] + " " + values["story_read"],
        values["story_hindsight"],
        "For coaching, the evidence supports a modest message: **read the arm for pace, the ball for place.** "
        "Base positions close to the league average are hard to beat from this footage, and the one "
        "pre-contact cue we can see tells a digger how hard the ball will come, not where. Answering where "
        "to stand needs ball tracking in 3D (a second camera or higher frame rate) and labels that do not "
        "depend on the defenders' feet.",
    ])
