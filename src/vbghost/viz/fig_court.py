"""Court figures: ghost radar by zone, arrival heatmaps, per-digger recommended shifts."""
from __future__ import annotations

from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from vbghost.viz.court import D_MAX, W_MAX, W_MIN, draw_half_court
from vbghost.viz.results import DIGGERS, ZONE_LABELS, ZONES, as_ci, get
from vbghost.viz.style import (ACCENT, COL_W, DIGGER_MARKERS, DIGGER_NAMES, FULL_W, LINE, NEUTRAL,
                               NEUTRAL_LIGHT, note_axis)
from vbghost.viz.summaries import density_grid, usable_arrivals, zone_mean_positions

MIN_ZONE_N = 3
DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "ghost_density", [(1, 1, 1, 0), (0.82, 0.29, 0.36, 0.55), (0.55, 0.08, 0.16, 0.95)])


def _zones_present(df: pd.DataFrame) -> tuple[str, ...]:
    present = set(df["zone"].dropna().astype(str))
    return tuple(z for z in ZONES if z in present)


def _attacker_mark(ax: plt.Axes, sub: pd.DataFrame) -> None:
    att = sub[["att_d", "att_w"]].dropna()
    if len(att):
        ax.scatter(att["att_w"].mean(), att["att_d"].mean(), marker="v", s=36, color=NEUTRAL,
                   zorder=5, label="attacker (mean)")


def plot_positions(ax: plt.Axes, pos: pd.DataFrame) -> None:
    """Actual (hollow neutral) vs ghost (filled accent) with arrows; ``pos`` has d,w,gd,gw,digger."""
    for row in pos.itertuples():
        if not np.isfinite([row.d, row.w, row.gd, row.gw]).all():
            continue
        m = DIGGER_MARKERS[row.digger]
        ax.annotate("", xy=(row.gw, row.gd), xytext=(row.w, row.d), zorder=4,
                    arrowprops={"arrowstyle": "-|>", "color": ACCENT, "lw": 1.0,
                                "shrinkA": 3, "shrinkB": 3, "mutation_scale": 7})
        ax.scatter(row.w, row.d, marker=m, s=34, facecolor="white", edgecolor=NEUTRAL, lw=1.1, zorder=5)
        ax.scatter(row.gw, row.gd, marker=m, s=34, color=ACCENT, zorder=6)


def legend_handles() -> list[Line2D]:
    return [
        Line2D([], [], marker="o", ls="", mfc="white", mec=NEUTRAL, label="actual (mean)"),
        Line2D([], [], marker="o", ls="", color=ACCENT, label="ghost (mean)"),
        Line2D([], [], marker="v", ls="", color=NEUTRAL, label="attacker (mean)"),
    ] + [Line2D([], [], marker=DIGGER_MARKERS[k], ls="", color=NEUTRAL_LIGHT, label=DIGGER_NAMES[k])
         for k in DIGGERS]


def fig_radar(df: pd.DataFrame, radius: str) -> plt.Figure:
    zones = _zones_present(df)
    if not zones:
        fig, ax = plt.subplots(figsize=(COL_W, 2))
        note_axis(ax, "No attack zones in ghosts.parquet: radar not estimable.")
        return fig
    pos = zone_mean_positions(df, radius, zones)
    fig, axes = plt.subplots(1, len(zones), figsize=(FULL_W, 3.3), sharey=True)
    for i, (ax, zone) in enumerate(zip(np.atleast_1d(axes), zones)):
        sub = df[df["zone"] == zone]
        draw_half_court(ax, labels=False)
        if len(sub) < MIN_ZONE_N:
            ax.text(4.5, 4.5, f"n={len(sub)}: not estimable", ha="center", fontsize=7)
        else:
            _attacker_mark(ax, sub)
            plot_positions(ax, pos[pos["zone"] == zone])
        ax.set_title(f"{ZONE_LABELS[zone]}\nn = {len(sub)} attacks")
        ax.set_xlabel("w (m)")
        if i == 0:
            ax.set_ylabel("d: metres from net")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"Mean actual vs ghost digger positions, movement radius R = {radius} m", y=1.02)
    fig.subplots_adjust(wspace=0.1, bottom=0.16)
    return fig


def fig_arrival_heatmaps(df: pd.DataFrame) -> plt.Figure:
    zones = _zones_present(df)
    arr = usable_arrivals(df)
    fig, axes = plt.subplots(1, max(len(zones), 1), figsize=(FULL_W, 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    if not zones:
        note_axis(axes[0], "No attack zones: arrival density not estimable.")
        return fig
    extent = (W_MIN, W_MAX, -1.0, D_MAX)
    for i, (ax, zone) in enumerate(zip(axes, zones)):
        sub = arr[arr["zone"] == zone]
        draw_half_court(ax, show_attack_side=False, labels=False)
        ax.set_title(f"{ZONE_LABELS[zone]}\nn = {len(sub)} usable arrivals")
        ax.set_xlabel("w (m)")
        if i == 0:
            ax.set_ylabel("d: metres from net")
        if len(sub) < MIN_ZONE_N:
            ax.text(4.5, 4.5, "too few usable\narrivals: not estimable", ha="center", fontsize=7)
            continue
        dens = density_grid(sub["arr_d"].to_numpy(), sub["arr_w"].to_numpy(), extent)
        ax.imshow(dens, extent=(extent[0], extent[1], extent[3], extent[2]), cmap=DENSITY_CMAP,
                  zorder=1, interpolation="bilinear", aspect="equal")
        ax.add_patch(Rectangle((0, 0), 9, 9, fill=False, edgecolor=LINE, lw=0.8, zorder=4))
        ax.plot([0, 9], [3, 3], color=LINE, lw=0.6, ls="--", zorder=4)
        ax.scatter(sub["arr_w"], sub["arr_d"], s=3, color=NEUTRAL, alpha=0.5, zorder=3, lw=0)
        pos = zone_mean_positions(df, "1.0", (zone,))
        for row in pos.itertuples():
            ax.scatter(row.w, row.d, marker=DIGGER_MARKERS[row.digger], s=34, facecolor="white",
                       edgecolor=NEUTRAL, lw=1.1, zorder=5)
        ax.set_ylim(D_MAX, -0.8)
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=NEUTRAL, label="actual digger (mean)"),
               Line2D([], [], marker="o", ls="", ms=3, color=NEUTRAL, label="arrival point")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("Where attacked balls arrive (smoothed density), by attack zone", y=0.99)
    fig.subplots_adjust(wspace=0.08, bottom=0.2)
    return fig


def shift_table(role_moves: Mapping[str, Any]) -> pd.DataFrame:
    """Flatten ``metrics.role_moves`` to rows (zone, digger, axis, est, lo, hi); missing CI dropped."""
    rows = []
    for zone, block in role_moves.items():
        if not isinstance(block, Mapping):
            continue
        for k in DIGGERS:
            for axis in ("dd", "dw"):
                ci = as_ci(get(block, f"dig{k}.mean_{axis}"))
                if ci is not None:
                    rows.append({"zone": zone, "digger": k, "axis": axis, "n": get(block, "n"),
                                 "est": ci.est, "lo": ci.lo, "hi": ci.hi})
    return pd.DataFrame(rows, columns=["zone", "digger", "axis", "n", "est", "lo", "hi"])


def fig_shifts(metrics: Mapping[str, Any]) -> plt.Figure:
    tab = shift_table(get(metrics, "role_moves", {}) or {})
    radius = get(metrics, "role_moves_R", "?")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.3), sharey=True)
    if tab.empty:
        note_axis(axes[0], "role_moves missing: per-digger shifts not estimable.")
        axes[1].set_axis_off()
        return fig
    order = [z for z in ("all",) + ZONES if z in set(tab["zone"])]
    labels, ypos = [], {}
    for zi, zone in enumerate(order):
        for ki, k in enumerate(DIGGERS):
            y = zi * 4 + ki
            ypos[(zone, k)] = y
            labels.append((y, f"{ZONE_LABELS[zone].splitlines()[0]} - {k}"))
    titles = {"dd": "Depth shift dd (+ = deeper)",
              "dw": "Sideways shift dw (+ = to defenders' right)"}
    for ax, axis in zip(axes, ("dd", "dw")):
        sub = tab[tab["axis"] == axis]
        for row in sub.itertuples():
            y = ypos[(row.zone, row.digger)]
            sig = row.lo > 0 or row.hi < 0
            col = ACCENT if sig else NEUTRAL_LIGHT
            ax.plot([row.lo, row.hi], [y, y], color=col, lw=1.4)
            ax.scatter(row.est, y, marker=DIGGER_MARKERS[row.digger], s=22, color=col if sig else NEUTRAL,
                       zorder=3)
        ax.axvline(0, color=NEUTRAL, lw=0.6)
        ax.set_title(titles[axis])
        ax.set_xlabel("metres")
        for zi in range(1, len(order)):
            ax.axhline(zi * 4 - 1, color=NEUTRAL_LIGHT, lw=0.4)
    axes[0].set_yticks([y for y, _ in labels], [t for _, t in labels])
    axes[0].invert_yaxis()
    fig.suptitle(f"Recommended mean shift per digger (R = {radius} m), 95% CI; "
                 "accent = CI excludes 0", y=0.99)
    fig.subplots_adjust(wspace=0.08)
    return fig
