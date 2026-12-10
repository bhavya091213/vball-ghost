"""Publication figures (PNG 200 dpi + SVG) for the cue / timing / readiness analyses.

One restrained Okabe-Ito based palette: evidence strength is encoded by lightness of a
single blue (robust = dark, suggestive = light, none = grey); families in the timing
plot use fixed Okabe-Ito hues and are direct-labelled at the line ends.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EVIDENCE = {"robust": "#0b5394", "suggestive": "#8fb8de", "none": "#b8b8b8"}
FAMILY = {"pose": "#0072B2", "ball": "#E69F00", "diggers": "#009E73", "approach": "#CC79A7",
          "set": "#56B4E9", "block": "#D55E00"}
INK, MUTED = "#222222", "#666666"
TARGET_NAMES = {"cross_m": "line vs cross (m)", "arr_d": "depth (m)"}


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
        "svg.fonttype": "none", "font.family": "DejaVu Sans"})


def _save(fig: plt.Figure, out: Path, name: str) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def _v(e: dict[str, Any], k: str) -> float:
    return np.nan if e.get(k) is None else float(e[k])


def family_importance(cues: dict[str, Any], out: Path) -> list[str]:
    targets = {t: v for t, v in cues["targets"].items() if "family_importance" in v}
    if not targets:
        return []
    fig, axes = plt.subplots(1, len(targets), figsize=(3.6 * len(targets), 2.8), sharey=False)
    axes = np.atleast_1d(axes)
    best = []
    for ax, (t, v) in zip(axes, targets.items()):
        var = v["target_sd"] ** 2
        fams = [(f, e) for f, e in v["family_importance"].items() if f != "context"]
        fams.sort(key=lambda x: _v(x[1], "value"))
        for i, (f, e) in enumerate(fams):
            val, lo, hi = (_v(e, k) / var * 100 for k in ("value", "lo", "hi"))
            col = EVIDENCE[e.get("label", "none")]
            ax.barh(i, val, color=col, height=0.6)
            ax.plot([lo, hi], [i, i], color=INK, lw=1)
            ax.text(max(hi, 0) + 0.3, i, e.get("label", ""), va="center", fontsize=7, color=MUTED)
        ax.set_yticks(range(len(fams)), [f for f, _ in fams])
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("held-out skill lost without it (% variance)")
        ax.set_axisbelow(True)
        ax.set_title(f"{TARGET_NAMES.get(t, t)}", loc="left")
        if fams:
            best.append(fams[-1][0])
    fig.suptitle(f"Most informative cue family: {', '.join(dict.fromkeys(best))} "
                 "(bars = drop-family refit, 95% video-clustered CI)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "cue_family_importance")


def information_curve(timing: dict[str, Any], out: Path) -> list[str]:
    curves = timing["information"]["curves"]
    earliest = timing["information"]["earliest_offset"]
    fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (t, fams) in zip(axes, curves.items()):
        for fam, pts in fams.items():
            x = np.array([p["offset"] for p in pts])
            y, lo, hi = (np.array([_v(p, k) for p in pts]) * 100 for k in ("r2_gain", "r2_lo", "r2_hi"))
            col = FAMILY.get(fam, MUTED)
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, y, color=col, lw=2)
            ax.text(x[-1] + 0.2, y[-1], fam, color=col, va="center", fontsize=8)
            e = earliest[t].get(fam)
            if e is not None:
                yy = y[list(x).index(e)]
                ax.plot([e], [yy], "o", ms=6, color=col, mec="white", mew=1.5)
        ax.axvline(0, color=MUTED, lw=0.8, ls="--")
        ax.text(0.1, ax.get_ylim()[1] * 0.95, "contact", color=MUTED, fontsize=7, va="top")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("information available up to offset (frames from contact)")
        ax.set_title(TARGET_NAMES.get(t, t), loc="left")
    axes[0].set_ylabel("held-out skill over context (% variance)")
    first = {f: e for fams in earliest.values() for f, e in fams.items() if e is not None}
    msg = ", ".join(f"{f} from {e:+d}" for f, e in sorted(first.items(), key=lambda x: x[1]))
    fig.suptitle(f"When the destination becomes readable: {msg or 'no family beats context'} "
                 "(dot = earliest robust offset)", x=0.01, ha="left", fontsize=10,
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "information_vs_time")


def partial_dependence(cues: dict[str, Any], out: Path, top: list[tuple[str, str]]) -> list[str]:
    if not top:
        return []
    fig, axes = plt.subplots(1, len(top), figsize=(3.3 * len(top), 2.8))
    axes = np.atleast_1d(axes)
    for ax, (t, cue) in zip(axes, top):
        pdat = cues["targets"][t]["_partial"].get(cue)
        if not pdat:
            continue
        b = np.array(pdat["bins"])
        ax.errorbar(b[:, 0], b[:, 1], yerr=1.96 * b[:, 2], fmt="o", color=EVIDENCE["robust"],
                    ms=5, capsize=0, lw=1)
        xs = np.linspace(b[:, 0].min(), b[:, 0].max(), 20)
        ax.plot(xs, pdat["y_mean"] + pdat["slope"] * (xs - pdat["x_mean"]), color=MUTED, lw=1.5)
        ax.set_xlabel(cue)
        ax.set_ylabel(f"{TARGET_NAMES.get(t, t)}, other cues held fixed")
        ax.set_title(f"{cue} -> {TARGET_NAMES.get(t, t)}", loc="left", fontsize=9)
    fig.suptitle("Top cues: binned partial residuals (mean, 95% CI) with the linear fit",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "top_cue_partial_dependence")


def digger_onset(timing: dict[str, Any], out: Path) -> list[str]:
    dg = timing.get("diggers", {})
    if "speed_by_offset" not in dg:
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.0))
    sp = dg["speed_by_offset"]
    x = np.array([p["offset"] for p in sp])
    for arr, k in [(a1, None)]:
        y, lo, hi = (np.array([_v(p, kk) for p in sp]) for kk in ("value", "lo", "hi"))
        arr.fill_between(x, lo, hi, color=FAMILY["diggers"], alpha=0.2, lw=0)
        arr.plot(x, y, color=FAMILY["diggers"], lw=2)
    a1.axhline(dg["move_threshold_m_per_frame"], color=MUTED, lw=0.8, ls=":")
    a1.text(x[0], dg["move_threshold_m_per_frame"], " moving threshold", fontsize=7, color=MUTED,
            va="bottom")
    a1.set_xlabel("frames from contact")
    a1.set_ylabel("digger speed (m/frame)")
    a1.set_title("Mean digger speed", loc="left")
    d = [p for p in dg["direction"] if p["correct_rate"] is not None]
    if d:
        xd = np.array([p["offset"] for p in d])
        a2.plot(xd, [p["correct_rate"] * 100 for p in d], color=FAMILY["diggers"], lw=2)
        a2.plot(xd, [p["null_rate"] * 100 for p in d], color=MUTED, lw=1.5, ls="--")
        a2.text(xd[-1] + 0.2, d[-1]["correct_rate"] * 100, "actual", color=FAMILY["diggers"],
                fontsize=8, va="center")
        a2.text(xd[-1] + 0.2, d[-1]["null_rate"] * 100, "chance\n(same video)", color=MUTED,
                fontsize=7, va="center")
        for p in d:
            if p["label"] == "robust":
                a2.plot([p["offset"]], [p["correct_rate"] * 100], "o", color=FAMILY["diggers"],
                        mec="white", ms=5)
    for ax in (a1, a2):
        ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    a2.set_xlabel("frames from contact")
    a2.set_ylabel("movers heading towards the ball (%)")
    a2.set_title("Direction of movement", loc="left")
    on = dg["onset"].get("median_offset")
    fc = dg.get("first_correct_offset")
    fig.suptitle(f"Diggers typically start moving at {on if on is None else f'{on:+.0f}'} frames; "
                 f"direction beats chance from {fc if fc is None else f'{fc:+d}'}",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "digger_movement_onset")


def readiness_forest(ready: dict[str, Any], out: Path) -> list[str]:
    variants = [v for v in ("nearest_digger", "per_digger") if "odds_ratios" in ready.get(v, {})]
    if not variants:
        return []
    rows = [r["variable"] for r in ready[variants[0]]["odds_ratios"] if r["role"] == "state"]
    fig, ax = plt.subplots(figsize=(6.0, 0.45 * len(rows) + 1.2))
    off = {"nearest_digger": -0.15, "per_digger": 0.15}
    shade = {"nearest_digger": 1.0, "per_digger": 0.55}
    for v in variants:
        for r in ready[v]["odds_ratios"]:
            if r["role"] != "state" or r["variable"] not in rows:
                continue
            i = rows.index(r["variable"]) + off[v]
            col = EVIDENCE[r.get("label", "none")]
            ax.plot([_v(r, "or_lo"), _v(r, "or_hi")], [i, i], color=col, lw=1.5, alpha=shade[v])
            ax.plot([_v(r, "or_per_step")], [i], "o" if v == "nearest_digger" else "s",
                    color=col, ms=5, alpha=shade[v])
    ax.set_xscale("log")
    ax.axvline(1, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)), [f"{r} (per {_step(ready, variants[0], r)})" for r in rows])
    ax.invert_yaxis()
    ticks = [0.25, 0.5, 0.75, 1, 1.5, 2, 4]
    lo, hi = ax.get_xlim()
    ax.set_xticks([t for t in ticks if lo <= t <= hi], [f"{t:g}" for t in ticks if lo <= t <= hi])
    ax.minorticks_off()
    ax.set_xlabel("odds ratio for a dig (log scale), distance and flight time held fixed")
    ax.text(1.0, 1.01, "circle = nearest digger, square = per-digger rows; dark = robust, "
            "light blue = suggestive, grey = no evidence", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=7, color=MUTED)
    robust = [r["variable"] for v in variants for r in ready[v]["odds_ratios"]
              if r.get("label") == "robust"]
    fig.suptitle(f"Readiness cues with robust evidence: {', '.join(dict.fromkeys(robust)) or 'none'}",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "readiness_odds_ratios")


def _step(ready: dict[str, Any], v: str, var: str) -> str:
    r = next(x for x in ready[v]["odds_ratios"] if x["variable"] == var)
    return f"{r['step']:g} {r['unit'].split(' (')[0]}"


def make_all(cues: dict[str, Any], timing: dict[str, Any] | None, ready: dict[str, Any],
             out: Path, top: list[tuple[str, str]]) -> list[str]:
    _style()
    paths = family_importance(cues, out) + partial_dependence(cues, out, top)
    if timing is not None:
        paths += information_curve(timing, out) + digger_onset(timing, out)
    return paths + readiness_forest(ready, out)
