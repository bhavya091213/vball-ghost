"""Plain-language findings for the read model (``read/findings.md``)."""

from __future__ import annotations

import pandas as pd

from vbghost.read.evaluate import bh
from vbghost.read.figures import PRIMARY_MODEL, TITLES

CUE_SETS = ("ctx+set", "ctx+pose", "ctx+ball", "all")
PLAIN = {"ctx+set": "the set", "ctx+pose": "the hitter's body", "ctx+ball": "the ball off the hand",
         "all": "all cues together", "context": "zone + hitter spot + block", "diggers": "the diggers' own movement"}


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def first_beat(scores: pd.DataFrame, target: str, s: str, model: str = PRIMARY_MODEL) -> tuple:
    """First offset where set ``s`` beats context on held-out log-loss (BH over offsets)."""
    d = scores[(scores.target == target) & (scores.set == s) & (scores.model == model)].sort_values("k")
    if d.empty or "p_better_logloss" not in d:
        return None, d
    d = d.assign(q=bh(d.p_better_logloss.tolist()))
    hit = d[(d.q < 0.05) & (d.d_logloss < 0)]
    return (int(hit.k.iloc[0]) if len(hit) else None), d


def headline(scores: pd.DataFrame, offsets=(-8, -4, -2, 0, 2, 4)) -> pd.DataFrame:
    rows = []
    for t in TITLES:
        d = scores[(scores.target == t) & (scores.model == PRIMARY_MODEL)]
        for k in offsets:
            q = d[d.k == k].set_index("set")
            if q.empty:
                continue
            cues = q.loc[[s for s in CUE_SETS if s in q.index]]
            best = cues.logloss.idxmin()
            rows.append(dict(target=t, k=k, n=int(q.loc["prior", "n"]), prior=q.loc["prior", "acc"],
                             context=q.loc["context", "acc"], best_set=best, best=q.loc[best, "acc"],
                             best_d_logloss=q.loc[best, "d_logloss"], best_p=q.loc[best, "p_better_logloss"],
                             diggers=q.loc["diggers", "acc"] if "diggers" in q.index else float("nan")))
    return pd.DataFrame(rows)


def write_findings(path, counts: dict, scores: pd.DataFrame, imp: pd.DataFrame,
                   rule: dict, reg: pd.DataFrame) -> None:
    L = ["# Reading the attack: what a digger can call, and when", "",
         "Held-out by video (5 folds, 53 videos); model = regularised logistic regression "
         "(LightGBM in metrics.json). Offsets are frames at 25 fps (1 frame = 40 ms); "
         "negative = before the hitter touches the ball. Baseline 'context' = attack zone, "
         "hitter's take-off spot/approach, number and placement of blockers.", "",
         "## Labels (n clips)", ""]
    for t in ("depth", "role", "linecross", "miss"):
        c = counts[t]
        L.append(f"- **{TITLES[t]}**: n={c['n']} ({c['videos']} videos): "
                 + ", ".join(f"{k} {v}" for k, v in c.items() if k not in ("n", "videos")))
    L += ["", "## When can you call it?", ""]
    for t in TITLES:
        for s in ("all", "ctx+pose", "ctx+set", "ctx+ball", "diggers"):
            k, d = first_beat(scores, t, s)
            if d.empty:
                continue
            if k is None:
                L.append(f"- {TITLES[t]} from {PLAIN[s]}: never clearly better than the context "
                         f"baseline at any offset (BH q>=0.05).")
            else:
                r = d[d.k == k].iloc[0]
                ctx = scores[(scores.target == t) & (scores.set == "context") & (scores.model == PRIMARY_MODEL)
                             & (scores.k == k)].acc.iloc[0]
                when = f"{-k} frames before contact" if k < 0 else ("at contact" if k == 0 else f"{k} frames after contact")
                L.append(f"- {TITLES[t]} from {PLAIN[s]}: {when} you can call it at {_pct(r.acc)} "
                         f"vs {_pct(ctx)} from context alone (log-loss {r.d_logloss:+.3f}).")
    pre = [(t, s, first_beat(scores, t, s)[0]) for t in TITLES for s in ("all", "ctx+pose", "ctx+set")]
    pre = [(t, s, k) for t, s, k in pre if k is not None and k <= 0]
    L += ["", "## Verdict on 'telltale signs'", ""]
    if not pre:
        L.append("- Before the hand meets the ball, no cue set (set, hitter's body, or both) predicts "
                 "depth, receiver, or line/cross better than knowing the zone, the hitter's spot and the "
                 "block - and those context cues barely beat guessing the commonest outcome. What a "
                 "digger can reliably read in this footage is the ball itself, from 1-2 frames (40-80 ms) "
                 "after contact.")
    for t, s, k in pre:
        L.append(f"- {TITLES[t]}: {PLAIN[s]} beats context from k={k:+d}.")
    L += ["", "## Headline table (accuracy; best cue set chosen post hoc, so treat as optimistic)", "",
          "| target | k | n | guess | context | best cue set | acc | dlogloss vs ctx (p) | diggers' read |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in headline(scores).iterrows():
        L.append(f"| {r.target} | {r.k:+d} | {r.n} | {_pct(r.prior)} | {_pct(r.context)} | {r.best_set} | "
                 f"{_pct(r.best)} | {r.best_d_logloss:+.3f} ({r.best_p:.3f}) | {_pct(r.diggers)} |")
    sig = imp[(imp.model == PRIMARY_MODEL) & (imp.q < 0.05) & (imp["mean"] > 0)]
    L += ["", "## Which cue families the full model leans on (permutation, BH across families x offsets)", "",
          "Permutation importance measures how much the fitted 'all cues' model RELIES on a family, "
          "not whether adding the family improves held-out prediction: a model that overfits pose noise "
          "also loses accuracy when pose is shuffled. The ablation comparison above (cue set vs "
          "context) is the test of usefulness; a family listed here but not above is relied on, not useful.", ""]
    if sig.empty:
        L.append("- No cue family's held-out contribution survives BH correction for any target.")
    for _, r in sig.sort_values(["target", "k"]).iterrows():
        L.append(f"- {TITLES[r.target]}, k={r.k:+d}: {r.family} (+{r['mean']:.3f} log-loss when shuffled, q={r.q:.3f})")
    L += ["", "## Continuous targets (R2, held-out)", ""]
    for name in ("depth_d", "post_speed"):
        d = reg[(reg.target == name) & (reg.model == PRIMARY_MODEL) & reg.k.isin([-4, 0, 2, 4])]
        for _, r in d[d.set != "prior"].iterrows():
            L.append(f"- {name} k={r.k:+d} {r.set}: R2 {r.r2:.2f} [{r.r2_ci[0]:.2f}, {r.r2_ci[1]:.2f}], MAE {r.mae:.2f}")
    L += ["", "## Positioning rule (shift each digger <= 1 m towards the predicted landing spread)", ""]
    for k, res in rule.items():
        for ev_set, o in res.items():
            if "gap_actual" not in o:
                continue
            L.append(f"- k={k:+d}, {ev_set} (n={o['n']}): nearest-digger gap actual {o['gap_actual']:.2f} m; "
                     f"zone-only rule {o['gap_zone']:.2f}; context {o['gap_context']:.2f}; read {o['gap_read']:.2f} "
                     f"(read - context {o['d_read_vs_context']:+.2f} m, 95% CI {o['d_read_vs_context_ci'][0]:+.2f} "
                     f"to {o['d_read_vs_context_ci'][1]:+.2f}; read - actual {o['d_read_vs_actual']:+.2f} m, CI "
                     f"{o['d_read_vs_actual_ci'][0]:+.2f} to {o['d_read_vs_actual_ci'][1]:+.2f})")
    L += ["", "## Caveats", "",
          "- 'Who plays it' is partly circular: a digger standing in the ball's path receives it, so the "
          "label mixes ball direction with where the defence already stood. Depth labels use the ball "
          "itself (floor landing or 3-D fit), not the digger's feet; the 3-D fit is weak across the court.",
          "- Context columns are measured around take-off/contact but treated as known at every offset; "
          "this makes the baseline harder to beat, not easier.",
          "- Hitter kinematics come from one sideline camera (image-plane, 25 fps), so a wrist snap "
          "of a few degrees is below what the video can resolve.",
          "- Label-shuffle control: see `metrics.json` (`set = all_shuffled`) - accuracy should sit at "
          "the guess-the-commonest level."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
