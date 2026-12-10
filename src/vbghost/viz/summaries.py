"""Pure aggregations of ``ghosts.parquet`` used by figures and paper (inputs never modified)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from vbghost.viz.results import DIGGERS

log = logging.getLogger(__name__)


def radius_key(radius: float | str) -> str:
    """Normalise a radius to the column / metrics key form (``1`` -> ``"1.0"``)."""
    try:
        return f"{float(radius):.1f}"
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bad radius: {radius!r}") from exc


def require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"ghosts table lacks columns: {missing}")


def zone_mean_positions(df: pd.DataFrame, radius: float | str, zones: tuple[str, ...]) -> pd.DataFrame:
    """Mean actual and ghost position per (zone, digger); rows with NaN are skipped per digger."""
    r = radius_key(radius)
    rows = []
    for zone in zones:
        sub = df[df["zone"] == zone] if zone != "all" else df
        for k in DIGGERS:
            cols = [f"dig{k}_d", f"dig{k}_w", f"dig{k}_d_ghost_{r}", f"dig{k}_w_ghost_{r}"]
            require_columns(df, cols)
            ok = sub[cols].dropna()
            rows.append({
                "zone": zone, "digger": k, "n": int(len(ok)),
                "d": float(ok[cols[0]].mean()) if len(ok) else np.nan,
                "w": float(ok[cols[1]].mean()) if len(ok) else np.nan,
                "gd": float(ok[cols[2]].mean()) if len(ok) else np.nan,
                "gw": float(ok[cols[3]].mean()) if len(ok) else np.nan,
            })
    return pd.DataFrame(rows)


def usable_arrivals(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose arrival point is usable and finite."""
    mask = df["arr_d"].notna() & df["arr_w"].notna()
    if "arrival_usable" in df.columns:
        mask &= df["arrival_usable"].fillna(False).astype(bool)
    return df[mask]


def density_grid(d: np.ndarray, w: np.ndarray, extent: tuple[float, float, float, float],
                 cell: float = 0.25, sigma: float = 0.6) -> np.ndarray:
    """Gaussian-smoothed 2D density on a (d, w) grid; integrates to ~1 over the extent.

    ``extent`` = (w_min, w_max, d_min, d_max). Returns array [n_d, n_w].
    """
    w_min, w_max, d_min, d_max = extent
    if cell <= 0 or sigma <= 0:
        raise ValueError("cell and sigma must be positive")
    dd = np.asarray(d, dtype=float)
    ww = np.asarray(w, dtype=float)
    ok = np.isfinite(dd) & np.isfinite(ww)
    gw = np.arange(w_min + cell / 2, w_max, cell)
    gd = np.arange(d_min + cell / 2, d_max, cell)
    if not ok.any():
        return np.zeros((len(gd), len(gw)))
    D, W = np.meshgrid(gd, gw, indexing="ij")
    sq = (D[..., None] - dd[ok]) ** 2 + (W[..., None] - ww[ok]) ** 2
    dens = np.exp(-sq / (2 * sigma**2)).sum(-1) / (2 * np.pi * sigma**2 * ok.sum())
    return dens


MIN_COURT_SCORE = 0.6
MIN_DEEPEST_DIGGER_M = 4.0


def attach_court_score(df: pd.DataFrame, samples: pd.DataFrame | None) -> pd.DataFrame:
    """Return a copy with ``court_score`` joined from samples on (vid, clip) when it is missing."""
    if "court_score" in df.columns or samples is None or "court_score" not in samples.columns:
        if "court_score" not in df.columns:
            log.warning("court_score unavailable; example selection ignores calibration quality")
        return df
    cs = samples[["vid", "clip", "court_score"]].drop_duplicates(["vid", "clip"])
    return df.merge(cs, on=["vid", "clip"], how="left")


def example_tiers(df: pd.DataFrame) -> np.ndarray:
    """0 = court_score >= 0.6, usable 'good' arrival and deepest digger >= 4 m; 1 = usable good
    arrival only; 2 = any usable arrival; 3 = the rest. Missing columns never pass a criterion."""
    quality = df.get("arr_quality", pd.Series("none", index=df.index)).astype(str)
    usable = df.get("arrival_usable", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    court = df.get("court_score", pd.Series(np.nan, index=df.index)).astype(float) >= MIN_COURT_SCORE
    dcols = [f"dig{k}_d" for k in DIGGERS if f"dig{k}_d" in df.columns]
    deep = (df[dcols].max(axis=1) >= MIN_DEEPEST_DIGGER_M) if dcols else pd.Series(False, index=df.index)
    good = usable & (quality == "good")
    return np.where(good & court & deep, 0, np.where(good, 1, np.where(usable, 2, 3)))


def select_examples(df: pd.DataFrame, radius: float | str, n: int = 4,
                    one_per_video: bool = True) -> pd.DataFrame:
    """Clips with the largest model-internal gain among well-measured clips.

    Preferred (tier 0): court_score >= 0.6, usable ``good`` arrival and deepest digger >= 4 m.
    If fewer than ``n`` qualify, lower tiers fill the remaining slots and a note is logged.
    """
    r = radius_key(radius)
    require_columns(df, [f"improve_{r}", "vid", "clip"])
    ranked = (df.assign(_tier=example_tiers(df), _imp=df[f"improve_{r}"])
              .dropna(subset=["_imp"])
              .sort_values(["_tier", "_imp"], ascending=[True, False]))
    if one_per_video:
        ranked = ranked.drop_duplicates(subset=["vid"], keep="first")
    out = ranked.head(n)
    n_best = int((out["_tier"] == 0).sum())
    if n_best < min(n, len(out)) or len(out) < n:
        log.warning("only %d of %d example clips meet all quality criteria (court_score >= %.1f, good "
                    "arrival, deepest digger >= %.0f m); filled from lower tiers", n_best, n,
                    MIN_COURT_SCORE, MIN_DEEPEST_DIGGER_M)
    return out.drop(columns=["_tier", "_imp"])
