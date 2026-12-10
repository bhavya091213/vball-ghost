"""Statistical figures: improvement vs movement radius, cue coefficient forest plot."""
from __future__ import annotations

from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from vbghost.viz.results import RADII, as_ci, as_float, get, skipped_reason
from vbghost.viz.style import (ACCENT, ACCENT_LIGHT, COL_W, FULL_W, LABEL_COLORS, NEUTRAL,
                               NEUTRAL_LIGHT, note_axis)

CUE_NAMES = {
    "att_d": "attacker distance from net", "att_w_pin": "attacker distance from pin",
    "from_left": "attack from left of image", "att_vd": "approach speed towards net",
    "att_vw_o": "approach drift towards cross", "att_reach_rel": "contact height (reach)",
    "set_vx_o": "set speed along net (to cross)", "set_vy": "set vertical speed",
    "set_dw_o": "set lateral travel (to cross)", "n_block": "number of blockers",
    "block_rel_w_o": "block offset towards cross", "block_span": "block width",
    "att_shoulder_ang_o": "shoulder line angle (to cross)",
    "att_sh_hip_twist_o": "shoulder-hip twist (to cross)", "att_torso_lean_o": "torso lean (to cross)",
    "att_arm_elbow_ang": "hitting elbow angle", "att_arm_abduction": "hitting arm abduction",
    "att_arm_right": "right-arm hitter",
}
TARGET_TITLES = {"cross_m": "Cross-court shift of arrival (m; + = more cross)",
                 "arr_d": "Arrival depth (m; + = deeper)"}


def improvement_table(metrics: Mapping[str, Any]) -> pd.DataFrame:
    """Rows (radius, kind, est, lo, hi, share, median) for honest/naive mean gain in pp."""
    rows = []
    for r in RADII:
        for kind in ("honest", "naive"):
            ci = as_ci(get(metrics, ("improvement", r, kind, "mean_pp")))
            share = as_ci(get(metrics, ("improvement", r, kind, "share_gt_5pp")))
            rows.append({"radius": float(r), "kind": kind,
                         "est": ci.est if ci else np.nan, "lo": ci.lo if ci else np.nan,
                         "hi": ci.hi if ci else np.nan,
                         "share": share.est if share else np.nan,
                         "share_lo": share.lo if share else np.nan,
                         "share_hi": share.hi if share else np.nan,
                         "median": as_float(get(metrics, ("improvement", r, kind, "median_pp"))) or np.nan,
                         "n": get(metrics, ("improvement", r, kind, "n"))})
    return pd.DataFrame(rows)


def fig_improvement(metrics: Mapping[str, Any]) -> plt.Figure:
    tab = improvement_table(metrics)
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    if tab["est"].isna().all():
        note_axis(ax, "improvement section missing: not estimable.")
        return fig
    styles = {"honest": (ACCENT, "-", "o", "split-half (model-internal)"),
              "naive": (NEUTRAL, "--", "s", "naive (in-sample)")}
    for kind, (col, ls, mk, lab) in styles.items():
        sub = tab[(tab["kind"] == kind) & tab["est"].notna()]
        if sub.empty:
            continue
        if kind == "honest":
            ax.fill_between(sub["radius"], sub["lo"], sub["hi"], color=ACCENT_LIGHT, alpha=0.6, lw=0)
        else:
            ax.errorbar(sub["radius"], sub["est"], yerr=[sub["est"] - sub["lo"], sub["hi"] - sub["est"]],
                        fmt="none", ecolor=NEUTRAL_LIGHT, lw=1, capsize=2)
        ax.plot(sub["radius"], sub["est"], color=col, ls=ls, marker=mk, ms=4, label=lab)
    ax.axhline(0, color=NEUTRAL, lw=0.6)
    ax.set_xticks([float(r) for r in RADII])
    ax.set_xlabel("movement radius R (m)")
    ax.set_ylabel("mean gain in dig prob. (pp)")
    ax.legend(loc="lower right")
    ax.set_title("Ghost vs actual: model-internal gain in V, 95% CI")
    return fig


def cue_rows(target_block: Mapping[str, Any]) -> pd.DataFrame:
    """Coefficient rows for one target; rows without a label are context controls."""
    rows = []
    for c in target_block.get("coefficients", []) or []:
        ci = as_ci(c.get("effect_per_step_m"))
        if ci is None:
            continue
        label = c.get("label") or "control"
        rows.append({"cue": c.get("cue", "?"), "name": CUE_NAMES.get(c.get("cue"), c.get("cue", "?")),
                     "step": c.get("step"), "unit": c.get("unit", ""), "est": ci.est, "lo": ci.lo,
                     "hi": ci.hi, "label": label, "q_bh": c.get("q_bh")})
    return pd.DataFrame(rows, columns=["cue", "name", "step", "unit", "est", "lo", "hi", "label", "q_bh"])


def _fmt_step(step: Any, unit: str) -> str:
    try:
        s = f"{float(step):g}"
    except (TypeError, ValueError):
        s = "1"
    return f"+{s} {unit}".strip()


def cue_order(tables: list[pd.DataFrame]) -> list[tuple[str, str]]:
    """Union of (cue, tick label) over targets, first-seen order."""
    seen: dict[str, str] = {}
    for tab in tables:
        for r in tab.itertuples():
            seen.setdefault(r.cue, f"{r.name} ({_fmt_step(r.step, r.unit)})")
    return list(seen.items())


def fig_cue_forest(cues: Mapping[str, Any] | None) -> plt.Figure:
    targets = ("cross_m", "arr_d")
    blocks = {t: get(cues, ("targets", t)) for t in targets}
    reasons = {t: skipped_reason(b) for t, b in blocks.items()}
    tables = {t: cue_rows(b) for t, b in blocks.items() if not reasons[t]}
    order = cue_order(list(tables.values()))
    height = 1.6 if not order else 1.0 + 0.17 * len(order)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, height), sharey=True)
    ypos = {cue: i for i, (cue, _) in enumerate(order)}
    for ax, target in zip(axes, targets):
        ax.set_title(TARGET_TITLES[target])
        tab = tables.get(target)
        if reasons[target] or tab is None or tab.empty:
            note_axis(ax, f"not estimable: {reasons[target] or 'no coefficients reported'}")
            continue
        for row in tab.itertuples():
            yi = ypos[row.cue]
            col = LABEL_COLORS.get(row.label, NEUTRAL_LIGHT)
            ax.plot([row.lo, row.hi], [yi, yi], color=col, lw=1.6)
            ax.scatter(row.est, yi, color=col if row.label != "none" else NEUTRAL, s=14, zorder=3)
        ax.axvline(0, color=NEUTRAL, lw=0.6)
        ax.set_xlabel("effect per step on arrival (m), 95% CI")
    if order:
        axes[0].set_yticks(range(len(order)), [lab for _, lab in order], fontsize=6.3)
        axes[0].set_ylim(len(order) - 0.5, -0.5)
        handles = [Line2D([], [], color=LABEL_COLORS[k], lw=2, label=k)
                   for k in ("robust", "suggestive", "none", "control")]
        fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
        fig.subplots_adjust(wspace=0.08, bottom=0.17)
    return fig