"""Typed accessors for the evidence blocks of metrics.json (missing -> None, never a guess).

Gain kinds (all mean differences in percentage points, 95% CI from whole-video bootstrap):

- ``honest``: ghost minus actual under the split-half scorer (model-internal).
- ``naive``: ghost minus actual under the optimising model (in-sample, optimistic).
- ``ghost_minus_imitation``: ghost minus the imitation baseline (model-internal).
- ``realised_all`` / ``realised_independent``: P(dug) at the OBSERVED arrival point, ghost
  minus actual, under the out-of-fold scorer kernel.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from vbghost.viz.results import CI, RADII, as_ci, as_float, get

KINDS = ("honest", "ghost_minus_imitation", "realised_all", "realised_independent")
KIND_LABELS = {"honest": "model-internal gain (ghost - actual)",
               "ghost_minus_imitation": "ghost - imitation (model-internal)",
               "realised_all": "realised arrival, all (biased to actual)",
               "realised_independent": "realised arrival, independent arrivals"}
CONTROLS = ("kde_uncond", "arrival_permuted", "shuffled_all")
CONTROL_LABELS = {"main": "main run", "kde_uncond": "context-free arrival (kde_uncond)",
                  "arrival_permuted": "arrival points permuted",
                  "shuffled_all": "all arrival columns shuffled",
                  "leak_zero": "leak fixed at 0", "leak_old": "leak at old bound"}
REALISED_PART = {"realised_all": "all", "realised_independent": "independent"}


def _summary(m: Mapping[str, Any], kind: str, r: str) -> Mapping[str, Any] | None:
    """Improvement summary dict for the main run; falls back to the older per-kind blocks."""
    block = get(m, ("summary_by_R", r, kind))
    if isinstance(block, Mapping):
        return block
    if kind in ("honest", "naive"):
        return get(m, ("improvement", r, kind))
    if kind == "ghost_minus_imitation":
        return get(m, ("ghost_minus_imitation", r))
    if kind in REALISED_PART:
        return get(m, ("realised_arrival", "by_R", r, REALISED_PART[kind]))
    return None


def gain_ci(m: Mapping[str, Any], kind: str, r: str) -> CI | None:
    return as_ci(get(_summary(m, kind, r), "mean_pp"))


def gain_n(m: Mapping[str, Any], kind: str, r: str) -> int | None:
    n = get(_summary(m, kind, r), "n")
    return int(n) if isinstance(n, (int, float)) and not isinstance(n, bool) else None


def control_block(m: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    """``kde_uncond`` / ``arrival_permuted`` / ``shuffled_all`` or ``leak_zero`` / ``leak_old``."""
    if name.startswith("leak_"):
        return get(m, ("controls", "leak_sensitivity", name[5:]))
    return get(m, ("controls", name))


def control_ci(m: Mapping[str, Any], name: str, kind: str, r: str) -> CI | None:
    if name == "main":
        return gain_ci(m, kind, r)
    return as_ci(get(control_block(m, name), ("by_R", r, kind, "mean_pp")))


def control_radii(m: Mapping[str, Any]) -> list[str]:
    radii = get(m, "config.control_radii") or get(m, "controls.kde_uncond.radii") or []
    return [f"{float(x):.1f}" for x in radii if as_float(x) is not None]


def robust_stats(m: Mapping[str, Any], scheme: str, kind: str, r: str) -> dict[str, float] | None:
    """Whole-pipeline rerun spread (``scheme`` = seed | video_bootstrap); None if absent."""
    block = get(m, ("robustness", scheme, "by_R", r, kind))
    if not isinstance(block, Mapping):
        return None
    out = {k: as_float(block.get(k)) for k in ("mean", "sd", "min", "max", "q025", "q975")}
    if any(v is None for v in (out["mean"], out["sd"], out["min"], out["max"])):
        return None
    out["n_ok"] = float(get(m, ("robustness", scheme, "n_ok"), len(block.get("values") or [])))
    return out


def imitation_share(m: Mapping[str, Any], r: str) -> float | None:
    return as_float(get(m, ("ghost_minus_imitation", r, "imitation_share_of_gain")))


def calibration(m: Mapping[str, Any], which: str = "raw") -> Mapping[str, Any] | None:
    """binary_scores dict for the value model (raw / isotonic / platt)."""
    block = get(m, ("value_recalibrated", which))
    if which == "raw" and not isinstance(block, Mapping):
        block = get(m, "value_validation")
    return block if isinstance(block, Mapping) else None


def role_move(m: Mapping[str, Any], digger: str, axis: str) -> CI | None:
    """Mean ghost-minus-actual shift over all attacks (axis ``dd`` depth, ``dw`` width)."""
    return as_ci(get(m, ("role_moves", "all", f"dig{digger}", f"mean_{axis}")))


def evidence_table(m: Mapping[str, Any]) -> pd.DataFrame:
    """Rows (kind, radius, est, lo, hi, n) for the evidence figure; NaN where missing."""
    rows = []
    for kind in KINDS:
        for r in RADII:
            ci = gain_ci(m, kind, r)
            rows.append({"kind": kind, "radius": float(r), "est": ci.est if ci else np.nan,
                         "lo": ci.lo if ci else np.nan, "hi": ci.hi if ci else np.nan,
                         "n": gain_n(m, kind, r)})
    return pd.DataFrame(rows)


def controls_frame(m: Mapping[str, Any], r: str) -> pd.DataFrame:
    """Rows (run, kind, est, lo, hi) at radius ``r`` for main, controls and leak modes."""
    rows = []
    for name in ("main",) + CONTROLS + ("leak_zero", "leak_old"):
        for kind in KINDS:
            ci = control_ci(m, name, kind, r)
            rows.append({"run": name, "kind": kind, "est": ci.est if ci else np.nan,
                         "lo": ci.lo if ci else np.nan, "hi": ci.hi if ci else np.nan})
    return pd.DataFrame(rows)
