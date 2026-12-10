"""Single-clip example panels: top-down radar next to the broadcast frame at contact."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from vbghost import config
from vbghost.geometry.court import apply_h, canonical_to_world
from vbghost.viz.court import draw_half_court
from vbghost.viz.fig_court import plot_positions
from vbghost.viz.results import DIGGERS
from vbghost.viz.style import ACCENT, DIGGER_MARKERS, FULL_W, NEUTRAL, note_axis
from vbghost.viz.summaries import radius_key


@dataclass(frozen=True)
class FrameInfo:
    path: Path | None
    H: np.ndarray | None  # image -> world at the shown frame, or None
    index: int
    note: str


def contact_index(samples: pd.DataFrame | None, vid: int, clip: int) -> int:
    """Contact frame index ``c`` from samples.parquet, else the annotated middle frame."""
    if samples is None or "c" not in samples.columns:
        return config.MID
    hit = samples[(samples["vid"] == vid) & (samples["clip"] == clip)]["c"].dropna()
    return int(hit.iloc[0]) if len(hit) else config.MID


def locate_frame(vid: int, clip: int, index: int, raw_root: Path | None,
                 court_root: Path | None) -> FrameInfo:
    """Find the frame jpg and the homography at ``index`` (only if ``ok`` there)."""
    if raw_root is None:
        return FrameInfo(None, None, index, "raw frames not found")
    clip_dir = raw_root / str(vid) / str(clip)
    path = clip_dir / f"{config.frame_id(clip, index)}.jpg"
    if not path.exists():
        path, index = clip_dir / f"{clip}.jpg", config.MID
    if not path.exists():
        return FrameInfo(None, None, index, f"frame missing: {path}")
    npz = court_root / str(vid) / f"{clip}.npz" if court_root else None
    if npz is None or not npz.exists():
        return FrameInfo(path, None, index, "no homography file")
    with np.load(npz) as z:
        H, ok = z["H"], z["ok"]
    if H.shape != (41, 3, 3) or not bool(ok[index]) or not np.isfinite(H[index]).all():
        return FrameInfo(path, None, index, "homography not ok at this frame")
    return FrameInfo(path, np.array(H[index]), index, "")


def canonical_to_image(dw: np.ndarray, attack_from: str, H_img_to_world: np.ndarray) -> np.ndarray:
    """Canonical (d, w) points -> image pixels through the inverse homography."""
    world = canonical_to_world(np.asarray(dw, dtype=float), attack_from)
    return apply_h(np.linalg.inv(H_img_to_world), world)


def _single_positions(row: pd.Series, r: str) -> pd.DataFrame:
    return pd.DataFrame([{"digger": k, "d": row[f"dig{k}_d"], "w": row[f"dig{k}_w"],
                          "gd": row[f"dig{k}_d_ghost_{r}"], "gw": row[f"dig{k}_w_ghost_{r}"]}
                         for k in DIGGERS])


def _draw_frame(ax: plt.Axes, row: pd.Series, r: str, info: FrameInfo) -> None:
    if info.path is None:
        note_axis(ax, f"broadcast frame unavailable ({info.note})")
        return
    img = plt.imread(info.path)
    ax.imshow(img)
    ax.set_axis_off()
    if info.H is None:
        ax.text(0.01, 0.98, f"positions not drawn: {info.note}", transform=ax.transAxes, va="top",
                fontsize=6, color="white", bbox={"facecolor": "black", "alpha": 0.5, "lw": 0})
        return
    pos = _single_positions(row, r)
    act = canonical_to_image(pos[["d", "w"]].to_numpy(), row["attack_from"], info.H)
    gho = canonical_to_image(pos[["gd", "gw"]].to_numpy(), row["attack_from"], info.H)
    h, w = img.shape[:2]
    for k, a, g in zip(pos["digger"], act, gho):
        if not (np.isfinite(a).all() and np.isfinite(g).all()):
            continue
        ax.annotate("", xy=g, xytext=a, arrowprops={"arrowstyle": "-|>", "color": ACCENT, "lw": 1.2})
        ax.scatter(*a, marker=DIGGER_MARKERS[k], s=30, facecolor="none", edgecolor="white", lw=1.3)
        ax.scatter(*g, marker=DIGGER_MARKERS[k], s=30, color=ACCENT, edgecolor="white", lw=0.5)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)


def _title(row: pd.Series, r: str) -> str:
    def pp(x: object) -> str:
        return f"{100 * float(x):+.1f} pp" if pd.notna(x) else "n/a"
    return (f"video {row['vid']}, clip {row['clip']} ({row.get('zone', '?')}); R={r} m: "
            f"model-internal gain {pp(row.get(f'improve_{r}'))}, realised-arrival "
            f"{pp(row.get(f'improve_realised_{r}'))}; outcome: {row.get('next_outcome', '?')}")


def fig_examples(rows: pd.DataFrame, radius: float | str, samples: pd.DataFrame | None,
                 raw_root: Path | None, court_root: Path | None) -> plt.Figure:
    r = radius_key(radius)
    n = max(len(rows), 1)
    fig, axes = plt.subplots(n, 2, figsize=(FULL_W, 2.45 * n),
                             gridspec_kw={"width_ratios": [0.72, 2.1]}, squeeze=False)
    if rows.empty:
        note_axis(axes[0, 0], "no clips with a model-internal gain: examples not available")
        axes[0, 1].set_axis_off()
        return fig
    for (ax_c, ax_f), (_, row) in zip(axes, rows.iterrows()):
        draw_half_court(ax_c, labels=False)
        plot_positions(ax_c, _single_positions(row, r))
        if pd.notna(row.get("att_d")) and pd.notna(row.get("att_w")):
            ax_c.scatter(row["att_w"], row["att_d"], marker="v", s=36, color=NEUTRAL, zorder=5)
        if pd.notna(row.get("arr_d")) and pd.notna(row.get("arr_w")):
            ax_c.scatter(row["arr_w"], row["arr_d"], marker="*", s=70, color="#E9A23B",
                         edgecolor=NEUTRAL, lw=0.4, zorder=7)
        ax_c.set_ylabel("d (m)")
        ax_c.set_xlabel("w (m)")
        info = locate_frame(int(row["vid"]), int(row["clip"]),
                            contact_index(samples, int(row["vid"]), int(row["clip"])), raw_root,
                            court_root)
        _draw_frame(ax_f, row, r, info)
        ax_f.set_title(_title(row, r), fontsize=7, loc="left")
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=NEUTRAL, label="actual"),
               Line2D([], [], marker="o", ls="", color=ACCENT, label="ghost"),
               Line2D([], [], marker="v", ls="", color=NEUTRAL, label="attacker"),
               Line2D([], [], marker="*", ls="", color="#E9A23B", ms=9, label="arrival point")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(hspace=0.25, wspace=0.05, bottom=0.06)
    return fig
