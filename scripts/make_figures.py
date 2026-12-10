"""Generate all paper figures (PNG 200 dpi + SVG) from a results directory.

Usage:
  .venv\\Scripts\\python.exe scripts\\make_figures.py --results D:\\Data\\vball-ghost-defender\\derived\\results --out paper\\figures
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from vbghost import config
from vbghost.viz import examples, fig_court, fig_evidence, fig_stats, style
from vbghost.viz.hindsight import write_gap_figure
from vbghost.viz.results import Results, get, load_results
from vbghost.viz.summaries import attach_court_score, radius_key, select_examples

log = logging.getLogger("make_figures")
ANALYSIS_FIGS = ("information_vs_time", "digger_movement_onset", "readiness_odds_ratios")


def _read_samples(path: Path) -> pd.DataFrame:
    """vid, clip, contact frame c and (if present) court_score from samples.parquet."""
    names = set(pq.ParquetFile(path).schema_arrow.names)
    return pd.read_parquet(path, columns=[c for c in ("vid", "clip", "c", "court_score") if c in names])


def _samples_table(res: Results, explicit: str | None) -> pd.DataFrame | None:
    candidates = [Path(explicit)] if explicit else []
    src = get(res.metrics, "source")
    if isinstance(src, str):
        candidates.append(Path(src))
    candidates.append(config.derived_dir() / "samples.parquet")
    for p in candidates:
        if p.exists():
            return _read_samples(p)
    log.warning("samples.parquet not found; using the annotated middle frame as contact")
    return None


def _raw_root() -> Path | None:
    try:
        return config.find_raw_root()
    except (FileNotFoundError, RuntimeError) as exc:
        log.warning("raw frames not found (%s); example frames will be blank", exc)
        return None


def copy_analysis_figures(res: Results, out: Path) -> list[Path]:
    """Reuse the figures written by the analysis step (PNG + SVG) without redrawing them."""
    copied = []
    for name in ANALYSIS_FIGS:
        for ext in ("png", "svg"):
            src = res.analysis_dir / "figures" / f"{name}.{ext}"
            if src.exists():
                dst = out / f"analysis_{name}.{ext}"
                shutil.copyfile(src, dst)
                copied.append(dst)
            else:
                log.warning("analysis figure missing: %s", src)
    return copied


def make_all(res: Results, out: Path, radius: str, n_examples: int,
             samples_path: str | None = None) -> list[Path]:
    if res.ghosts is None:
        raise FileNotFoundError("ghosts.parquet is required for figures")
    style.apply_style()
    out.mkdir(parents=True, exist_ok=True)
    df = res.ghosts
    written = []
    written += style.save(fig_court.fig_radar(df, radius), out, f"radar_R{radius}")
    written += style.save(fig_stats.fig_improvement(res.metrics), out, "improvement_vs_radius")
    written += style.save(fig_evidence.fig_evidence(res.metrics, radius), out, "evidence_by_radius")
    written += style.save(fig_court.fig_arrival_heatmaps(df), out, "arrival_heatmaps")
    written += style.save(fig_court.fig_shifts(res.metrics), out, "digger_shifts")
    written += style.save(fig_stats.fig_cue_forest(res.cues), out, "cue_forest")
    written += write_gap_figure(res.root, out)
    samples = _samples_table(res, samples_path)
    rows = select_examples(attach_court_score(df, samples), radius, n=n_examples)
    fig = examples.fig_examples(rows, radius, samples, _raw_root(),
                                config.derived_dir() / "court")
    written += style.save(fig, out, "examples")
    written += copy_analysis_figures(res, out)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, help="dir with ghosts.parquet + metrics.json")
    ap.add_argument("--analysis", default=None, help="analysis dir (default <results>/analysis)")
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--radius", default="1.0", help="movement radius for radar/examples")
    ap.add_argument("--extra-radii", nargs="*", default=[], help="additional radar radii")
    ap.add_argument("--n-examples", type=int, default=4)
    ap.add_argument("--samples", default=None, help="samples.parquet (for contact frame index)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    res = load_results(args.results, args.analysis)
    out = Path(args.out)
    written = make_all(res, out, radius_key(args.radius), args.n_examples, args.samples)
    style.apply_style()
    for r in args.extra_radii:
        written += style.save(fig_court.fig_radar(res.ghosts, radius_key(r)), out, f"radar_R{radius_key(r)}")
    for p in written:
        log.info("wrote %s", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
