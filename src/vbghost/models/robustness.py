"""Outer robustness loop: rerun the whole cross-fitted pipeline over seeds / video bootstraps.

The clustered CIs in the main run resample rows with predictions held fixed. This loop
captures the extra spread from refitting everything: (a) new fold assignments, half splits
and optimiser starts (``seed`` replicates), and (b) a video-level bootstrap refit (videos
drawn with replacement; duplicates keep their ``vid`` so they stay in the same fold).
Each replicate runs in its own process with single-threaded BLAS/torch.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
SUMMARY_KEYS = ("honest", "ghost_minus_imitation", "realised_all", "realised_independent")


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)
    logging.getLogger().setLevel(logging.ERROR)


def _est(summary: dict) -> float:
    return float(summary["mean_pp"]["est"]) if "mean_pp" in summary else float("nan")


def bootstrap_videos(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    vids = df["vid"].unique()
    draw = np.random.default_rng(seed).choice(vids, size=len(vids), replace=True)
    return pd.concat([df[df["vid"] == v] for v in draw], ignore_index=True)


def replicate(job: tuple) -> dict:
    """job = (kind, k, samples, cfg). Returns per-R point estimates (pp); never raises."""
    from vbghost.models.checks import summarise
    from vbghost.models.pipeline import run

    kind, k, samples, cfg = job
    try:
        data = bootstrap_videos(samples, 10_000 + k) if kind == "video_bootstrap" else samples
        rcfg = replace(cfg, seed=k if kind == "seed" else cfg.seed)
        _, metrics, _ = run(data, rcfg, say=lambda s: None, fit_final=False)
        cols_summary = metrics["summary_by_R"]
        return {"kind": kind, "k": k, "ok": True,
                "by_R": {r: {key: _est(e[key]) for key in SUMMARY_KEYS if key in e}
                         for r, e in cols_summary.items()}}
    except Exception as exc:  # reported, not swallowed: the caller counts and lists failures
        return {"kind": kind, "k": k, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _spread(reps: list[dict]) -> dict:
    ok = [r for r in reps if r["ok"]]
    out: dict = {"n_ok": len(ok), "n_failed": len(reps) - len(ok),
                 "errors": [r["error"] for r in reps if not r["ok"]]}
    if not ok:
        return out
    by_r: dict = {}
    for r in ok[0]["by_R"]:
        by_r[r] = {}
        for key in SUMMARY_KEYS:
            vals = np.array([rep["by_R"][r].get(key, np.nan) for rep in ok], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                by_r[r][key] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                                "min": float(vals.min()), "max": float(vals.max()),
                                "q025": float(np.quantile(vals, 0.025)), "q975": float(np.quantile(vals, 0.975)),
                                "values": vals.round(3).tolist()}
    out["by_R"] = by_r
    return out


def outer_loop(samples: pd.DataFrame, cfg, n_seeds: int, n_boot_refits: int, jobs: int,  # noqa: ANN001
               arrival_name: str) -> dict:
    """Light replicates (no controls, fixed arrival family, small row bootstrap)."""
    light = replace(cfg, negative_control=False, arrival_models=(arrival_name,), ghost_arrival=arrival_name,
                    n_boot=20, radii=cfg.control_radii)
    work = [("seed", cfg.seed + 1 + i, samples, light) for i in range(n_seeds)]
    work += [("video_bootstrap", i, samples, light) for i in range(n_boot_refits)]
    if not work:
        return {}
    # children inherit the environment at spawn, i.e. BEFORE they import numpy/torch
    saved = {v: os.environ.get(v) for v in THREAD_VARS}
    os.environ.update({v: "1" for v in THREAD_VARS})
    try:
        with ProcessPoolExecutor(max_workers=max(1, jobs), initializer=_init_worker) as pool:
            reps = list(pool.map(replicate, work))
    finally:
        for v, old in saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old
    out = {"config": {"n_seeds": n_seeds, "n_video_bootstrap_refits": n_boot_refits,
                      "arrival_model": arrival_name, "radii": list(light.radii)},
           "seed": _spread([r for r in reps if r["kind"] == "seed"]),
           "video_bootstrap": _spread([r for r in reps if r["kind"] == "video_bootstrap"])}
    for kind in ("seed", "video_bootstrap"):
        if out[kind]["n_failed"]:
            log.error("%d %s replicates failed: %s", out[kind]["n_failed"], kind, out[kind]["errors"][:3])
    return out
