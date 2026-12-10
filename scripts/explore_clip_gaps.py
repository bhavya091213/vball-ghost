"""Print the clip-gap histogram and transition table to choose ``max_gap``.

Usage: .venv\\Scripts\\python.exe scripts\\explore_clip_gaps.py [--max-gap N]
Needs the raw dataset (annotations.txt) under the data root's kaggle\\ dir.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from vbghost.config import RawDatasetNotFoundError
from vbghost.events.outcome import DEFAULT_MAX_GAP, next_clip_outcome
from vbghost.io.annotations import list_clips

BINS = [0, 30, 60, 90, 120, 150, 200, 300, 500, 1000, 5000, np.inf]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-gap", type=int, default=DEFAULT_MAX_GAP)
    args = ap.parse_args(argv)
    try:
        clips = list_clips()
    except RawDatasetNotFoundError as exc:
        print(f"Raw dataset not available: {exc}", file=sys.stderr)
        return 1
    print(f"{len(clips)} clips in {clips['vid'].nunique()} videos")
    print(clips["group_activity"].value_counts().to_string(), "\n")

    df = clips.sort_values(["vid", "clip"])
    nxt = df.groupby("vid")[["clip", "group_activity"]].shift(-1)
    pairs = df.assign(gap=nxt["clip"] - df["clip"], nxt=nxt["group_activity"]).dropna()

    print("Gap histogram (all consecutive clip pairs, frames):")
    print(pd.cut(pairs["gap"], BINS, right=False).value_counts(sort=False).to_string(), "\n")
    spk = pairs[pairs["group_activity"].str.endswith("spike")]
    print("Gap histogram after spikes:")
    print(pd.cut(spk["gap"], BINS, right=False).value_counts(sort=False).to_string(), "\n")
    print("Gap quantiles after spikes:", spk["gap"].quantile([.1, .25, .5, .75, .9]).to_dict())

    print("\nTransition table spike -> next activity (gap <= max_gap):")
    near = spk[spk["gap"] <= args.max_gap]
    print(pd.crosstab(near["group_activity"], near["nxt"]).to_string(), "\n")
    print("Transition table spike -> next activity (gap > max_gap):")
    far = spk[spk["gap"] > args.max_gap]
    print(pd.crosstab(far["group_activity"], far["nxt"]).to_string() if len(far) else "(none)")

    out = next_clip_outcome(clips, max_gap=args.max_gap)
    print(f"\nOutcomes with max_gap={args.max_gap}:")
    print(out["outcome"].value_counts().to_string())
    for g in (60, 90, 120, 150, 200, 300, 500):
        counts = next_clip_outcome(clips, max_gap=g)["outcome"].value_counts().to_dict()
        print(f"  max_gap={g:4d}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
