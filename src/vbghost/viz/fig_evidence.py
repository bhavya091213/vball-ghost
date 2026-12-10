"""Evidence figure: model-internal gain vs. imitation vs. the realised-arrival check, plus controls."""
from __future__ import annotations

from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np

from vbghost.viz import evidence as ev
from vbghost.viz.style import ACCENT, FULL_W, NEUTRAL, NEUTRAL_LIGHT, note_axis

KIND_STYLE = {"honest": (ACCENT, "o", "-"), "ghost_minus_imitation": ("#E9A23B", "s", "-"),
              "realised_all": (NEUTRAL_LIGHT, "v", "--"), "realised_independent": (NEUTRAL, "D", "-")}
OFFSETS = dict(zip(ev.KINDS, (-0.045, -0.015, 0.015, 0.045)))
RUN_SHORT = {"main": "main run", "kde_uncond": "context-free arrival", "arrival_permuted":
             "arrivals permuted", "shuffled_all": "all arrivals shuffled", "leak_zero": "leak = 0",
             "leak_old": "leak at old bound"}
SHORT = {"honest": "model-internal", "ghost_minus_imitation": "ghost - imitation",
         "realised_all": "realised, all*", "realised_independent": "realised, independent"}


def _panel_by_radius(ax: plt.Axes, m: Mapping[str, Any]) -> None:
    tab = ev.evidence_table(m)
    if tab["est"].isna().all():
        note_axis(ax, "evidence blocks missing: not estimable.")
        return
    for kind in ev.KINDS:
        sub = tab[(tab["kind"] == kind) & tab["est"].notna()]
        if sub.empty:
            continue
        col, mk, ls = KIND_STYLE[kind]
        x = sub["radius"] + OFFSETS[kind]
        ax.errorbar(x, sub["est"], yerr=[sub["est"] - sub["lo"], sub["hi"] - sub["est"]], color=col,
                    marker=mk, ms=3.5, ls=ls, lw=1, capsize=2, label=SHORT[kind])
    ax.axhline(0, color=NEUTRAL, lw=0.6)
    ax.set_xticks(sorted(tab["radius"].unique()))
    ax.set_xlabel("movement radius R (m)")
    ax.set_ylabel("mean change in dig prob. (pp), 95% CI")
    ax.set_title("Ghost evidence by radius")
    ax.legend(loc="lower left", fontsize=6)


def _panel_controls(ax: plt.Axes, m: Mapping[str, Any], r: str) -> None:
    tab = ev.controls_frame(m, r)
    runs = [run for run in tab["run"].unique() if tab[tab["run"] == run]["est"].notna().any()]
    if not runs:
        note_axis(ax, f"controls missing at R = {r} m: not estimable.")
        return
    y = np.arange(len(runs))
    for kind in ev.KINDS:
        sub = tab[tab["kind"] == kind].set_index("run").reindex(runs)
        ok = sub["est"].notna().to_numpy()
        if not ok.any():
            continue
        col, mk, _ = KIND_STYLE[kind]
        yy = y[ok] + OFFSETS[kind] * 4
        s = sub[ok]
        ax.errorbar(s["est"], yy, xerr=[s["est"] - s["lo"], s["hi"] - s["est"]], fmt=mk, color=col,
                    ms=3.5, lw=1, capsize=1.5)
    ax.axvline(0, color=NEUTRAL, lw=0.6)
    ax.set_yticks(y, [RUN_SHORT[run] for run in runs], fontsize=6.3)
    ax.set_ylim(len(runs) - 0.5, -0.5)
    ax.set_xlabel("mean change in dig prob. (pp), 95% CI")
    ax.set_title(f"Controls and leak modes, R = {r} m (colours as left)")


def fig_evidence(m: Mapping[str, Any], control_radius: str = "1.0") -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    _panel_by_radius(axes[0], m)
    _panel_controls(axes[1], m, control_radius)
    fig.text(0.01, -0.03, "* all usable arrivals; biased towards actual positions because a touched "
             "ball's arrival label is the toucher's feet.", fontsize=6, color=NEUTRAL)
    fig.subplots_adjust(wspace=0.42)
    return fig
