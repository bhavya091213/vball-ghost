"""Read model: what a digger can call (depth, who plays it, line/cross) and when.

Usage: python scripts/run_read_model.py --out D:/Data/vball-ghost-defender/derived/results/read
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vbghost.config import derived_dir
from vbghost.read import evaluate as ev
from vbghost.read import figures as fg
from vbghost.read import kinematics as K
from vbghost.read.labels import build_labels, label_counts
from vbghost.read.models import video_folds
from vbghost.read.pipeline import predictions_frame, run_all, with_bh
from vbghost.read.positioning import DIGGERS, evaluate_rule
from vbghost.read.report import write_findings

log = logging.getLogger("read")
RULE_OFFSETS = (0, 2)
RADII = (0.5, 1.0, 1.5, 2.0)
HEADLINE_R = 1.0


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def load_inputs(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    der = derived_dir()
    s = pd.read_parquet(der / "samples.parquet")
    labels = build_labels(s, pd.read_parquet(der / "arrival3d.parquet"))
    u = s.loc[labels.index]
    cache = out / "series_cache.npz"
    if cache.exists():
        series = K.load_cache(cache)
    else:
        with np.load(der / "sequences.npz") as z:
            seqs = {k: z[k] for k in z.files}
        series = K.load_series(u, seqs)
        K.save_cache(series, cache)
    return u, labels, series


def positioning(u, labels, folds, probs, out: Path) -> dict:
    """Rule at k=0 / +2 from held-out depth probabilities (logit; pre-specified)."""
    boots_fn = lambda v: ev.boot_samples(v, n_boot=1000, seed=11)  # noqa: E731
    res, ghost_pos = {}, {}
    for k in RULE_OFFSETS:
        p = {"zone": None, "context": probs[("depth", k)][("context", "logit")],
             "read": probs[("depth", k)][("all", "logit")]}
        res[k], pos = evaluate_rule(u, labels, folds, p, HEADLINE_R, boots_fn)
        if k == 0:
            ghost_pos[HEADLINE_R] = pos["read"]
            for r in RADII:
                if r != HEADLINE_R:
                    _, pr = evaluate_rule(u, labels, folds, {"read": p["read"]}, r,
                                          lambda v: ev.boot_samples(v, n_boot=10))
                    ghost_pos[r] = pr["read"]
    write_ghosts(u, labels, ghost_pos, out / "ghosts_read.parquet")
    return res


def write_ghosts(u: pd.DataFrame, labels: pd.DataFrame, ghost_pos: dict, path: Path) -> None:
    """Same columns as derived/results/ghosts.parquet; V_* (value-model) columns are NaN."""
    template = pd.read_parquet(derived_dir() / "results" / "ghosts.parquet")
    g = template.set_index(["vid", "clip"]).reindex(
        pd.MultiIndex.from_arrays([u.vid.astype(int), u["clip"].astype(int)], names=["vid", "clip"])
    ).reset_index()
    for c in g.columns:
        if c.startswith(("V_", "P_real", "improve")):
            g[c] = np.nan
    D0 = np.stack([u[[f"dig{k}_d", f"dig{k}_w"]].to_numpy(float) for k in DIGGERS], 1)
    pts = labels.reindex(u.index)[["pt_d", "pt_w"]].to_numpy(float)
    gap0 = np.linalg.norm(D0 - pts[:, None], axis=-1).min(1)
    for r, P in ghost_pos.items():
        for j, k in enumerate(DIGGERS):
            g[f"dig{k}_d_ghost_{r}"], g[f"dig{k}_w_ghost_{r}"] = P[:, j, 0], P[:, j, 1]
            g[f"dig{k}_dd_{r}"], g[f"dig{k}_dw_{r}"] = P[:, j, 0] - D0[:, j, 0], P[:, j, 1] - D0[:, j, 1]
        g[f"improve_{r}"] = gap0 - np.linalg.norm(P - pts[:, None], axis=-1).min(1)
    for c in ("attack_from", "digL_d", "digL_w", "digM_d", "digM_w", "digR_d", "digR_w", "att_d", "att_w"):
        g[c] = u[c].to_numpy()
    g[template.columns].to_parquet(path, index=False)


def report_only(out: Path, fig_dir: Path) -> None:
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    imps = with_bh(json.loads((out / "importance.json").read_text(encoding="utf-8")))
    (out / "importance.json").write_text(json.dumps(imps, indent=1, default=_json), encoding="utf-8")
    scores, imp = pd.DataFrame(m["classification"]), pd.DataFrame(imps)
    fg.accuracy_vs_time(scores, fig_dir)
    fg.feature_importance(imp, fig_dir)
    fg.confusion(pd.read_parquet(out / "predictions.parquet"), fig_dir)
    rule = {int(k): v for k, v in m["positioning_rule"].items()}
    write_findings(out / "findings.md", m["label_counts"], scores, imp, rule, pd.DataFrame(m["regression"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=derived_dir() / "results" / "read")
    ap.add_argument("--fig-dir", type=Path, default=Path(__file__).resolve().parents[1] / "paper" / "figures")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild figures/findings from saved metrics, importance and predictions")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.report_only:
        report_only(a.out, a.fig_dir)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    u, labels, series = load_inputs(a.out)
    counts = label_counts(labels)
    log.info("labels %s", counts)
    folds = video_folds(u.vid.astype(int))
    R = run_all(u, labels, series, folds, n_jobs=a.jobs)
    log.info("models done %.0fs", time.time() - t0)
    rule = positioning(u, R["labels"], folds, R["probs"], a.out)
    scores, imp, reg = (pd.DataFrame(R[k]) for k in ("scores", "importance", "regression"))
    metrics = {"label_counts": counts, "n_folds": int(folds.nunique()), "classification": R["scores"],
               "regression": R["regression"], "positioning_rule": {str(k): v for k, v in rule.items()},
               "notes": "CIs: 2.5-97.5 percentiles of a video-clustered bootstrap; p_better_*: one-sided "
                        "bootstrap p that the set beats its baseline (context for cue sets, prior for "
                        "context/zone)."}
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=_json), encoding="utf-8")
    (a.out / "importance.json").write_text(json.dumps(R["importance"], indent=1, default=_json), encoding="utf-8")
    predictions_frame(u, R["labels"], R["probs"]).to_parquet(a.out / "predictions.parquet", index=False)
    R["labels"].to_parquet(a.out / "labels.parquet")
    report_only(a.out, a.fig_dir)
    log.info("done in %.0fs -> %s", time.time() - t0, a.out)


if __name__ == "__main__":
    main()
