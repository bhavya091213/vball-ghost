"""Build derived\\samples.parquet and derived\\sequences.npz (one row per spike clip).

Usage: .venv\\Scripts\\python.exe scripts\\build_samples.py [--max-gap N]
           [--only-with-court] [--out DIR] [--min-court-score S]
Needs the raw dataset (annotations.txt) for the clip list and outcomes, the extras
(tracks, ball) and, per clip, derived\\court\\ and derived\\pose\\ outputs. Clips without
court/pose still get a row (usable=False / NaN pose) unless --only-with-court is given,
in which case the number of skipped spike clips is printed. Rows whose court is not
``ok`` at the contact frame or scores below ``--min-court-score`` (default 0.4) are kept
with ``usable=False`` (``court_not_ok_at_c`` / ``court_low_score``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vbghost.config import RawDatasetNotFoundError
from vbghost.events.outcome import DEFAULT_MAX_GAP, next_clip_outcome
from vbghost.features.build import MIN_COURT_SCORE
from vbghost.features.dataset import build_all, court_path, iter_inputs, write_outputs
from vbghost.features.qa import qa_summary
from vbghost.io.annotations import list_clips


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-gap", type=int, default=DEFAULT_MAX_GAP)
    ap.add_argument("--only-with-court", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-court-score", type=float, default=MIN_COURT_SCORE)
    args = ap.parse_args(argv)
    try:
        clips = list_clips()
    except RawDatasetNotFoundError as exc:
        print(f"Raw dataset not available: {exc}", file=sys.stderr)
        return 1
    keep = None
    spikes = next_clip_outcome(clips, max_gap=args.max_gap)
    if args.only_with_court:
        keep = [(v, c) for v, c in zip(spikes["vid"], spikes["clip"]) if court_path(v, c).is_file()]
        print(f"--only-with-court: {len(keep)} of {len(spikes)} spike clips have court output; "
              f"{len(spikes) - len(keep)} skipped")
    df, seqs = build_all(iter_inputs(clips, args.max_gap, keep), args.min_court_score)
    # dup_of_prev: near-duplicate re-annotation of the previous spike (same play); models
    # must group by vid (they do) and may drop these rows to avoid double counting.
    # outcome (Categorical, same value as next_outcome), outcome_source, outcome_conf,
    # terminal: see vbghost.events.rally_outcome.
    extra = spikes[["vid", "clip", "next_activity", "dup_of_prev", "outcome",
                    "outcome_source", "outcome_conf", "terminal"]]
    df = df.merge(extra, on=["vid", "clip"], how="left", validate="one_to_one")
    df["dup_of_prev"] = df["dup_of_prev"].astype("boolean")
    pq, npz = write_outputs(df, seqs, args.out)
    print(f"wrote {pq} ({len(df)} rows) and {npz}\n")
    print(qa_summary(df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
