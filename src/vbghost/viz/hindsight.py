"""Hindsight gaps on balls that reached the floor: nearest-digger distance to the landing.

Uses the outcome (the observed landing), so every number here is an upper bound on what
positioning could have saved, not a prediction. Intervals resample whole videos.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from vbghost.models.evaluate import cluster_bootstrap
from vbghost.viz.results import CI

HINDSIGHT_FILE = "ghosts_hindsight.parquet"
MISS_FILE = "miss_clips.csv"
AUDIT_FILE = "floor_audit.csv"
PRIMARY_VERDICTS = ("floor_untouched", "floor_after_touch")
STRICT_VERDICTS = ("floor_untouched",)
SHIFTS = (0.5, 1.0, 1.5, 2.0)
WITHIN = (1.0, 2.0, 3.0)
COURT_HALF = 9.0  # m: depth and width of one half court
N_BOOT = 400
SEED = 0


@dataclass(frozen=True)
class GapSummary:
    """Nearest-digger gap distribution for one subset of floor landings."""

    label: str
    n: int
    n_vid: int
    median: CI
    within: dict[float, CI]   # share of landings with gap <= r (r in WITHIN)
    remaining: dict[float, CI]  # median gap left after a <= R m shift
    closed: dict[float, CI]   # share fully closed by a <= R m shift (gap <= R)


def load_hindsight(root: Path) -> pd.DataFrame | None:
    path = Path(root) / HINDSIGHT_FILE
    return pd.read_parquet(path) if path.exists() else None


def load_miss_clips(root: Path) -> pd.DataFrame | None:
    path = Path(root) / MISS_FILE
    return pd.read_csv(path) if path.exists() else None


@dataclass(frozen=True)
class AuditedLandings:
    """Floor landings before and after the by-eye audit (``floor_audit.csv``)."""

    before: pd.DataFrame           # automatic selection (arr_floor, in court)
    primary: pd.DataFrame          # audited: floor_untouched + floor_after_touch
    strict: pd.DataFrame           # audited: floor_untouched only
    verdicts: dict[str, int]       # verdict counts over the audited clips (empty if unaudited)
    audited: bool
    arrival_ok: int = 0            # clips whose arrival frame was judged correct
    n_audited: int = 0


def load_audit(root: Path) -> pd.DataFrame | None:
    path = Path(root) / AUDIT_FILE
    return pd.read_csv(path, encoding="utf-8") if path.exists() else None


def audited_landings(df: pd.DataFrame, root: Path) -> AuditedLandings:
    """Split the automatic floor landings by the by-eye audit; fall back to the automatic set."""
    before = floor_landings(df)
    audit = load_audit(root)
    if audit is None:
        return AuditedLandings(before, before, before.iloc[0:0], {}, False)
    key = audit[["vid", "clip", "verdict"]].drop_duplicates(["vid", "clip"])
    m = before.merge(key, on=["vid", "clip"], how="left")
    prim = m[m.verdict.isin(PRIMARY_VERDICTS)].reset_index(drop=True)
    strict = m[m.verdict.isin(STRICT_VERDICTS)].reset_index(drop=True)
    return AuditedLandings(before, prim, strict, {str(k): int(v) for k, v in audit.verdict.value_counts().items()},
                           True, int((audit.arrival_point_ok == "yes").sum()), len(audit))


def nearest_gap(df: pd.DataFrame) -> np.ndarray:
    """Distance (m) from the landing to the nearest of the three diggers at contact."""
    d = np.stack([np.hypot(df[f"dig{k}_d"] - df.arr_d, df[f"dig{k}_w"] - df.arr_w) for k in "LMR"], 1)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(d).any(axis=1), np.nanmin(np.where(np.isfinite(d), d, np.inf), 1),
                        np.nan)


def floor_landings(df: pd.DataFrame) -> pd.DataFrame:
    """True floor landings inside the defending half court, with the nearest-digger gap."""
    sel = ((df.arr_floor == True) & df.arr_d.between(0, COURT_HALF)  # noqa: E712
           & df.arr_w.between(0, COURT_HALF))
    out = df.loc[sel].copy()
    out["gap"] = nearest_gap(out)
    return out[np.isfinite(out.gap)].reset_index(drop=True)


def _ci(values: np.ndarray, groups: np.ndarray, fn) -> CI:
    r = cluster_bootstrap(lambda idx: fn(values[idx]), groups, n_boot=N_BOOT, seed=SEED)
    return CI(r["est"], r["lo"], r["hi"])


def summarise(df: pd.DataFrame, label: str) -> GapSummary | None:
    if len(df) < 5:
        return None
    gap, groups = df.gap.to_numpy(float), df.vid.to_numpy()
    remaining = {r: _ci(np.maximum(gap - r, 0.0), groups, np.median) for r in SHIFTS}
    return GapSummary(
        label=label, n=len(df), n_vid=int(df.vid.nunique()), median=_ci(gap, groups, np.median),
        within={r: _ci(gap, groups, lambda g, r=r: float(np.mean(g <= r))) for r in WITHIN},
        remaining=remaining,
        closed={r: _ci(gap, groups, lambda g, r=r: float(np.mean(g <= r))) for r in SHIFTS},
    )


def fig_gap_ecdf(landings: pd.DataFrame):
    """ECDF of the nearest-digger gap, and of the gap left after a <= R m shift."""
    import matplotlib.pyplot as plt

    from vbghost.viz import style

    style.apply_style()
    fig, ax = plt.subplots(figsize=(style.COL_W, 2.4))
    if landings is None or landings.empty:
        style.note_axis(ax, "Hindsight gaps: not estimable (no floor landings).")
        return fig
    gap = np.sort(landings.gap.to_numpy(float))
    y = np.arange(1, len(gap) + 1) / len(gap)
    ax.step(gap, y, where="post", color=style.NEUTRAL, lw=1.4, label="actual (no shift)")
    shades = np.linspace(0.35, 1.0, len(SHIFTS))
    for r, a in zip(SHIFTS, shades):
        rem = np.sort(np.maximum(gap - r, 0.0))
        ax.step(rem, y, where="post", color=style.ACCENT, alpha=a, lw=1.0, label=f"after <= {r:g} m shift")
    ax.set_xlabel("Distance from landing to nearest digger (m)")
    ax.set_ylabel("Share of audited floor landings")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.set_title(f"Hindsight gaps, n = {len(gap)} audited floor landings", loc="left")
    return fig


def write_gap_figure(results_root: Path, out_dir: Path) -> list[Path]:
    from vbghost.viz import style

    df = load_hindsight(results_root)
    land = None if df is None else audited_landings(df, results_root).primary
    return style.save(fig_gap_ecdf(land), out_dir, "hindsight_gap_ecdf")
