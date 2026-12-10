"""Shared figure style: one accent (ghost) colour, neutral greys for actual positions."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ACCENT = "#D1495B"  # ghost / recommended
ACCENT_LIGHT = "#F2B8BF"
NEUTRAL = "#4A4E57"  # actual
NEUTRAL_LIGHT = "#B9BCC2"
COURT_FILL = "#F4F1EA"
LINE = "#8A8F98"
LABEL_COLORS = {"robust": ACCENT, "suggestive": "#E9A23B", "none": NEUTRAL_LIGHT, "control": "#7C8FA6"}
DIGGER_MARKERS = {"L": "o", "M": "s", "R": "D"}
DIGGER_NAMES = {"L": "left digger", "M": "middle digger", "R": "right digger"}
COL_W = 3.4  # single paper column, inches
FULL_W = 7.0
DPI = 200


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": LINE, "axes.linewidth": 0.6,
        "xtick.color": NEUTRAL, "ytick.color": NEUTRAL, "axes.labelcolor": NEUTRAL,
        "font.family": "DejaVu Sans", "svg.fonttype": "none", "figure.dpi": 100,
        "legend.frameon": False,
    })


def save(fig: "plt.Figure", out_dir: str | Path, name: str) -> list[Path]:
    """Write ``name.png`` (200 dpi) and ``name.svg``; close the figure."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.svg"]
    fig.savefig(paths[0], dpi=DPI, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def note_axis(ax: "plt.Axes", text: str) -> None:
    """Blank an axis and print an explicit 'not estimable' note."""
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=7, color=NEUTRAL, wrap=True,
            transform=ax.transAxes)
