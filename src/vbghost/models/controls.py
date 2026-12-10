"""Negative controls and sensitivity runs for the cross-fitted ghost pipeline.

* ``shuffled_all``: every arrival column shuffled across rows for EVERY model (arrival,
  kernel, flight). The kernel is then refit on noise and flattens, so this only tests that
  the pipeline does not manufacture gains from a meaningless value function. It does NOT
  test whether the gain needs attack context.
* ``arrival_permuted``: real kernel and flight model; only the arrival models are trained
  on arrival points permuted across arrival rows (context decoupled from where balls go).
* ``kde_uncond``: real kernel with the context-free arrival density.
* leak sensitivity: kernel leak fixed at ~0 and at the v1 bound (<= 0.3775).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd

from vbghost.models import evaluate as ev
from vbghost.models.checks import summarise
from vbghost.models.features import arrival_rows

SHUFFLE_COLS = ("arr_d", "arr_w", "arr_quality", "arr_track_role", "flight_frames")
KERNEL_KEYS = ("a", "b", "c", "e", "leak")


def _kernel_means(kernels: list[dict], which: str) -> dict:
    return {k: float(np.mean([getattr(kd[which], k) for kd in kernels])) for k in KERNEL_KEYS}


def _value_auc(df: pd.DataFrame, cols: dict, cfg) -> dict | None:  # noqa: ANN001
    vids, dug = df["vid"].to_numpy(), df["dug"].to_numpy(dtype=float)
    return ev.binary_scores(cols["V_actual"], dug, vids, cfg.n_boot, cfg.seed).get("auc")


def _fit_arrivals(arr_df: pd.DataFrame, folds: list, cfg, name: str) -> list:  # noqa: ANN001
    from vbghost.models.pipeline import make_arrival

    usable = arrival_rows(arr_df).to_numpy()
    return [make_arrival(name, cfg, cfg.seed + f).fit(arr_df.iloc[tr[usable[tr]]])
            for f, (tr, _) in enumerate(folds)]


def _run(df: pd.DataFrame, folds: list, cfg, name: str, fits: list, imit_pos: np.ndarray | None,  # noqa: ANN001
         say: Callable[[str], None], arr_df: pd.DataFrame | None = None) -> dict:
    from vbghost.models.pipeline import crossfit_values

    radii = cfg.control_radii
    cols, kernels = crossfit_values(df, folds, cfg, name, fits, imit_pos, radii, say, arr_df)
    return {"radii": list(radii), "by_R": summarise(df, cols, radii, cfg.n_boot, cfg.seed),
            "value_auc": _value_auc(df, cols, cfg),
            "kernel_score_mean": _kernel_means(kernels, "score")}


def shuffled_all(df: pd.DataFrame, folds: list, cfg, name: str, say: Callable[[str], None]) -> dict:  # noqa: ANN001
    perm = np.random.default_rng(cfg.seed + 7).permutation(len(df))
    shuf = df.copy()
    for c in SHUFFLE_COLS:
        if c in shuf.columns:
            shuf[c] = df[c].to_numpy()[perm]
    fits = _fit_arrivals(shuf, folds, cfg, name)
    # dug is not shuffled, so value_auc is still against the real outcomes
    return _run(shuf, folds, cfg, name, fits, None, say) | {
        "description": "all arrival columns shuffled for every model; kernel refit on noise"}


def arrival_permuted(df: pd.DataFrame, folds: list, cfg, name: str, imit_pos: np.ndarray,  # noqa: ANN001
                     say: Callable[[str], None]) -> dict:
    usable = np.flatnonzero(arrival_rows(df).to_numpy())
    perm = np.random.default_rng(cfg.seed + 11).permutation(usable)
    arr_df = df.copy()
    for c in ("arr_d", "arr_w"):
        vals = df[c].to_numpy().copy()
        vals[usable] = df[c].to_numpy()[perm]
        arr_df[c] = vals
    fits = _fit_arrivals(arr_df, folds, cfg, name)
    return _run(df, folds, cfg, name, fits, imit_pos, say, arr_df=arr_df) | {
        "description": "real kernel/flight; arrival models trained on arrival points permuted across rows"}


def kde_uncond(df: pd.DataFrame, folds: list, cfg, fits: list, imit_pos: np.ndarray,  # noqa: ANN001
               say: Callable[[str], None]) -> dict:
    return _run(df, folds, cfg, "kde_uncond", fits, imit_pos, say) | {
        "description": "real kernel/flight; context-free arrival density (kde_uncond)"}


def leak_sensitivity(df: pd.DataFrame, folds: list, cfg, name: str, fits: list, imit_pos: np.ndarray,  # noqa: ANN001
                     say: Callable[[str], None]) -> dict:
    out = {}
    for mode in ("zero", "old"):
        say(f"  leak sensitivity: {mode}")
        out[mode] = _run(df, folds, replace(cfg, leak_mode=mode), name, fits, imit_pos, say)
    return out


def run_all(df: pd.DataFrame, folds: list, cfg, name: str, fits: dict, imit_pos: np.ndarray,  # noqa: ANN001
            say: Callable[[str], None]) -> dict:
    say("control: shuffled arrivals for every model (v1 negative control)")
    out = {"shuffled_all": shuffled_all(df, folds, cfg, name, say)}
    say("control: arrival model trained on permuted arrivals, real kernel")
    out["arrival_permuted"] = arrival_permuted(df, folds, cfg, name, imit_pos, say)
    if "kde_uncond" in fits:
        say("control: context-free arrivals (kde_uncond), real kernel")
        out["kde_uncond"] = kde_uncond(df, folds, cfg, fits["kde_uncond"], imit_pos, say)
    say("leak sensitivity")
    out["leak_sensitivity"] = leak_sensitivity(df, folds, cfg, name, fits[name], imit_pos, say)
    return out
