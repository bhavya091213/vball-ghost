"""Cue / timing / readiness analysis: "what tells a digger where and when to move".

    python scripts/run_analysis.py                       # real derived/samples.parquet
    python scripts/run_analysis.py --synthetic           # planted-effect validation run

Writes cues.json, timing.json, readiness.json and findings.md into --out and figures
(PNG 200 dpi + SVG) into paper/figures (or --figures).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vbghost.analysis.cues import run_cues  # noqa: E402
from vbghost.analysis.features import restrict_usable  # noqa: E402
from vbghost.analysis.figures import make_all  # noqa: E402
from vbghost.analysis.readiness import run_readiness  # noqa: E402
from vbghost.analysis.report import findings_markdown  # noqa: E402
from vbghost.analysis.synth_cues import make_synthetic  # noqa: E402
from vbghost.analysis.timing import run_timing  # noqa: E402
from vbghost.config import derived_dir  # noqa: E402

log = logging.getLogger("run_analysis")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o)}")


def _clean(x: Any) -> Any:
    """Replace NaN/inf floats with None so the JSON is strict."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def _write_json(obj: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(_clean(obj), indent=1, default=_json_default), encoding="utf-8")


def top_cues(cues: dict[str, Any], k: int = 3) -> list[tuple[str, str]]:
    """Up to k (target, cue) pairs: robust first, then suggestive, by p."""
    from vbghost.analysis.features import CONTEXT

    rank = {"robust": 0, "suggestive": 1}
    cands = [(rank[r["label"]], r["effect_per_step_m"]["p"] or 1.0, t, r["cue"])
             for t, v in cues["targets"].items() for r in v.get("coefficients", [])
             if r.get("label") in rank and r["cue"] not in CONTEXT]
    return [(t, c) for _, _, t, c in sorted(cands)[:k]]


def load(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, np.ndarray] | None, str]:
    if args.synthetic:
        data = make_synthetic(n=args.n_synth, seed=args.seed)
        return data.samples, data.sequences, f"synthetic, n={args.n_synth}, seed={args.seed}"
    samples = pd.read_parquet(args.samples)
    seq = None
    if Path(args.sequences).is_file():
        with np.load(args.sequences, allow_pickle=False) as z:
            seq = {k: z[k] for k in z.files}
    else:
        log.warning("no sequences file at %s: timing analysis skipped", args.sequences)
    n_all = len(samples)
    samples, seq = restrict_usable(samples, seq)
    log.info("kept %d/%d usable rows", len(samples), n_all)
    return samples, seq, f"real data, {Path(args.samples).name} ({len(samples)}/{n_all} usable rows)"


def main() -> None:
    d = derived_dir()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", default=str(d / "samples.parquet"))
    p.add_argument("--sequences", default=str(d / "sequences.npz"))
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--n-synth", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None,
                   help="default derived/results/analysis (…/analysis_synthetic with --synthetic)")
    p.add_argument("--figures", "--fig-dir", dest="figures", default=None,
                   help="default paper/figures (paper/figures/synthetic_validation with --synthetic)")
    args = p.parse_args()
    suffix = "_synthetic" if args.synthetic else ""
    args.out = args.out or str(d / "results" / f"analysis{suffix}")
    args.figures = args.figures or str(ROOT / "paper" / "figures" /
                                       ("synthetic_validation" if args.synthetic else ""))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message=".*feature names.*")
    samples, seq, source = load(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log.info("A. cues (%d rows) ...", len(samples))
    cues = run_cues(samples)
    log.info("B. timing ...")
    timing = run_timing(samples, seq) if seq is not None else None
    log.info("C. readiness ...")
    ready = run_readiness(samples)
    figs = make_all(cues, timing, ready, Path(args.figures), top_cues(cues))
    meta = {"source": source, "n_rows": int(len(samples))}
    _write_json({**meta, **cues}, out / "cues.json")
    _write_json({**meta, **(timing or {"skipped": "no sequences"})}, out / "timing.json")
    _write_json({**meta, **ready}, out / "readiness.json")
    (out / "findings.md").write_text(findings_markdown(cues, timing, ready, source, figs),
                                     encoding="utf-8")
    log.info("wrote %s and %d figure files to %s", out, len(figs), args.figures)


if __name__ == "__main__":
    main()
