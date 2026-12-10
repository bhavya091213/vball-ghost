"""Top-down half court in the canonical defending frame (net at top, w left->right)."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from vbghost.viz.style import COURT_FILL, LINE, NEUTRAL

D_MIN, D_MAX = -4.6, 9.8
W_MIN, W_MAX = -0.8, 9.8


def draw_half_court(ax: plt.Axes, show_attack_side: bool = True, labels: bool = True) -> None:
    """Defending half (d 0..9, w 0..9) with net, 3 m line and a strip of the attacking side."""
    ax.add_patch(Rectangle((0, 0), 9, 9, facecolor=COURT_FILL, edgecolor=LINE, lw=0.9, zorder=0))
    ax.plot([0, 9], [3, 3], color=LINE, lw=0.7, ls="--", zorder=1)
    ax.plot([-0.5, 9.5], [0, 0], color=NEUTRAL, lw=2.2, zorder=2, solid_capstyle="butt")
    if show_attack_side:
        ax.plot([0, 0], [0, D_MIN], color=LINE, lw=0.5, zorder=1)
        ax.plot([9, 9], [0, D_MIN], color=LINE, lw=0.5, zorder=1)
        ax.plot([0, 9], [-3, -3], color=LINE, lw=0.5, ls="--", zorder=1)
    ax.set_xlim(W_MIN, W_MAX)
    ax.set_ylim(D_MAX, D_MIN if show_attack_side else -0.8)
    ax.set_aspect("equal")
    ax.set_xticks([0, 3, 6, 9])
    ax.set_yticks([0, 3, 6, 9])
    if labels:
        ax.set_xlabel("w: metres from defenders' left sideline")
        ax.set_ylabel("d: metres from net")
    ax.tick_params(length=0, pad=2)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
