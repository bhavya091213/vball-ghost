"""Train and cross-validate the ghost-defender models; write results to derived/results.

Usage:
    python scripts/train_models.py                      # derived/samples.parquet
    python scripts/train_models.py --samples PATH
    python scripts/train_models.py --synthetic [--n-rows 1000 --n-vids 55]
    python scripts/train_models.py --quick              # fewer folds/samples/bootstraps
    python scripts/train_models.py --outer-seeds 5 --boot-refits 20 --jobs 10   # robustness loop

Outputs (under --out, default <data root>/derived/results):
    ghosts.parquet   per-row V_actual / V_imitation / V_ghost_R, improvements, ghost coords
    metrics.json     headline metrics with video-clustered bootstrap CIs, sizes, config
    models/*.pkl     final models fit on all rows
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vbghost.config import derived_dir  # noqa: E402
from vbghost.models.pipeline import PipelineConfig, run  # noqa: E402
from vbghost.models.robustness import outer_loop  # noqa: E402
from vbghost.synth import make_samples  # noqa: E402


def _json_default(o: object) -> object:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=Path, default=derived_dir() / "samples.parquet")
    p.add_argument("--synthetic", action="store_true", help="use the synthetic generator instead")
    p.add_argument("--n-rows", type=int, default=1000)
    p.add_argument("--n-vids", type=int, default=55)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=400)
    p.add_argument("--quick", action="store_true", help="3 folds, 128 samples, 100 bootstraps")
    p.add_argument("--no-negative-control", action="store_true", help="skip controls and leak sensitivity")
    p.add_argument("--outer-seeds", type=int, default=5, help="whole-pipeline reruns with new seeds")
    p.add_argument("--boot-refits", type=int, default=20, help="video-bootstrap whole-pipeline refits")
    p.add_argument("--jobs", type=int, default=10, help="processes for the outer loop")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger("train_models")
    t0 = time.time()
    if args.synthetic:
        df = make_samples(args.n_rows, args.n_vids, args.seed)
        source = f"synthetic(n_rows={args.n_rows}, n_vids={args.n_vids}, seed={args.seed})"
        out = args.out or derived_dir() / "results_synthetic"
    else:
        if not args.samples.is_file():
            log.error("samples not found: %s (run the feature builder, or use --synthetic)", args.samples)
            return 2
        df = pd.read_parquet(args.samples)
        source = str(args.samples)
        out = args.out or derived_dir() / "results"
    cfg = PipelineConfig(seed=args.seed, n_folds=args.folds, n_boot=args.n_boot,
                         negative_control=not args.no_negative_control)
    if args.quick:
        cfg = replace(cfg, n_folds=3, n_samples=128, n_boot=100, n_iter=30)

    def say(msg: str) -> None:
        log.info("[%6.1fs] %s", time.time() - t0, msg)

    ghosts, metrics, final = run(df, cfg, say)
    if args.outer_seeds or args.boot_refits:
        say(f"outer loop: {args.outer_seeds} seeds + {args.boot_refits} video-bootstrap refits on {args.jobs} processes")
        metrics["robustness"] = outer_loop(df, cfg, args.outer_seeds, args.boot_refits, args.jobs,
                                           metrics["ghost_arrival_model"])
    metrics = {"source": source, "runtime_s": round(time.time() - t0, 1), **metrics}
    if args.synthetic:
        from vbghost.synth import TRUE_KERNEL

        metrics["synthetic_truth"] = {"kernel": TRUE_KERNEL.__dict__}
    (out / "models").mkdir(parents=True, exist_ok=True)
    ghosts.to_parquet(out / "ghosts.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default), encoding="utf-8")
    for name, model in final.items():
        with open(out / "models" / f"{name}.pkl", "wb") as fh:
            pickle.dump(model, fh)
    say(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
