"""Check the rally-outcome thresholds and report the spike outcome distribution.

Usage: .venv\\Scripts\\python.exe scripts\\explore_rally_outcomes.py
Prints (1) the consecutive-clip gap histogram around the rally break, (2) how often a
winpoint's side differs from the side receiving the next rally (should be ~100% if
``X_winpoint`` = X won), by gap, and (3) the outcome distribution of all spike clips.
Needs the raw dataset (annotations.txt) under the data root's kaggle\\ dir.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from vbghost.config import RawDatasetNotFoundError
from vbghost.events.rally_outcome import RALLY_GAP, next_clip_outcome
from vbghost.io.annotations import list_clips

GAP_BINS = [0, 120, 150, 200, 250, 300, 400, 500, 1000, np.inf]
WP_BINS = [0, 600, 800, 1000, 1500, 3000, np.inf]


def winpoint_agreement(clips: pd.DataFrame) -> pd.DataFrame:
    """For every winpoint: gap to the next non-winpoint clip that opens a new rally and
    whether that clip's side (the receiver) differs from the winpoint side."""
    rows = []
    for _, s in clips.sort_values("clip").groupby("vid"):
        acts, cl = s["group_activity"].tolist(), s["clip"].to_numpy()
        for i, a in enumerate(acts):
            if not a.endswith("winpoint"):
                continue
            j = i + 1
            while j < len(acts) and acts[j].endswith("winpoint"):
                j += 1
            if j < len(acts) and cl[j] - cl[j - 1] > RALLY_GAP:
                rows.append({"gap": cl[j] - cl[i], "agree": acts[j][0] != a[0],
                             "first": acts[j][2:]})
    return pd.DataFrame(rows)


def main() -> int:
    try:
        clips = list_clips()
    except RawDatasetNotFoundError as exc:
        print(f"Raw dataset not available: {exc}", file=sys.stderr)
        return 1
    df = clips.sort_values(["vid", "clip"])
    gaps = df.groupby("vid")["clip"].diff().dropna()
    print("Consecutive-clip gaps (frames):")
    print(pd.cut(gaps, GAP_BINS, right=False).value_counts(sort=False).to_string(), "\n")

    wa = winpoint_agreement(clips)
    print("Winpoint side != next-rally receiver side, by gap (frames):")
    print(wa.groupby(pd.cut(wa["gap"], WP_BINS), observed=True)["agree"]
          .agg(["mean", "sum", "size"]).to_string(), "\n")

    out = next_clip_outcome(clips)
    print(f"{len(out)} spike clips ({int(out['dup_of_prev'].sum())} duplicates)")
    vc = out["outcome"].value_counts()
    print(pd.DataFrame({"n": vc, "pct": (100 * vc / len(out)).round(1)}).to_string(), "\n")
    print(pd.crosstab(out["outcome"], out["outcome_source"]).to_string(), "\n")
    both = out.dropna(subset=["winner_winpoint", "winner_next_rally"])
    if len(both):
        agree = (both["winner_winpoint"] == both["winner_next_rally"]).mean()
        print(f"Spikes with both winner sources: {len(both)}, agreement {agree:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
