"""Template values for the 3D ball-trajectory attempt (Method 4.13, Limitations).

Counts and the focal length are computed from ``derived/arrival3d.parquet`` at build time.
The camera pose and validation figures come from runs of ``scripts/eval_ball3d.py`` that
print to the console and write no summary file; they are constants here and flagged in
notes_for_author.md as "from eval run, not regenerated".
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger
from vbghost.viz.results import Results

SEC = "4.13 / Limitations (3D ball)"
ARRIVAL3D = "arrival3d.parquet"
FROM_EVAL = "from eval run, not regenerated"
STATED = {
    "b3d_cam_back_m": "23",
    "b3d_cam_up_m": "10.7",
    "b3d_player_height_m": "1.82",
    "b3d_err_along": "0.15-0.57",
    "b3d_err_across": "1.7-2.4",
    "b3d_err_early": "7-9",
    "b3d_reach_share": "18-26%",
}
RERUN = {  # what a 2026-12-10 rerun of `eval_ball3d.py real` / `synth --n 200` printed, for checking
    "b3d_err_early": "rerun (real): median 7.4-9.0 m for K = 3-6 frames",
    "b3d_reach_share": "rerun (real): 18% with the full-window fit, 4-7% from 4-6 frames; 26% not reproduced",
    "b3d_err_along": "rerun prints world X/Y, not along/across; real K-frame fits |eX| 1.5-2.2 m, |eY| 6.8-8.9 m",
    "b3d_err_across": "see b3d_err_along",
}


def _arrival3d_path(res: Results) -> Path:
    return Path(res.root).parent / ARRIVAL3D


def ball3d_values(res: Results, led: Ledger) -> dict[str, str]:
    path = _arrival3d_path(res)
    vals = dict(STATED)
    for k, v in STATED.items():
        led.add(SEC, k, v, FROM_EVAL + (f"; {RERUN[k]}" if k in RERUN else ""))
    if not path.exists():
        led.add(SEC, ARRIVAL3D, NOT_ESTIMABLE, "file missing -> counts not estimable")
        return {**vals, "b3d_n": NOT_ESTIMABLE, "b3d_good": NOT_ESTIMABLE, "b3d_approx": NOT_ESTIMABLE,
                "b3d_none": NOT_ESTIMABLE, "b3d_focal": NOT_ESTIMABLE, "b3d_fps": NOT_ESTIMABLE}
    df = pd.read_parquet(path, columns=["vid", "fps", "quality", "focal"])
    q = df.quality.astype(str).value_counts()
    fps = df.groupby("vid").fps.first().round().astype(int).value_counts().sort_index()
    out = {**vals, "b3d_n": str(len(df)), "b3d_good": str(int(q.get("good", 0))),
           "b3d_approx": str(int(q.get("approx", 0))), "b3d_none": str(int(q.get("none", 0))),
           "b3d_focal": f"{df.focal.median():.0f}",
           "b3d_fps": ", ".join(f"{n} videos at {f} fps" for f, n in fps.items())}
    for k in ("b3d_n", "b3d_good", "b3d_approx", "b3d_none", "b3d_focal", "b3d_fps"):
        led.add(SEC, f"{ARRIVAL3D}: {k}", out[k], "computed at build time")
    return out
