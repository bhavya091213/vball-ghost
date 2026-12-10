"""Label construction for the read model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from vbghost.read.labels import build_labels, depth_class, label_counts, line_cross


def _samples() -> pd.DataFrame:
    base = dict(usable=True, att_d=-2.0, att_w=1.0, arr_floor=False, arr_block_touch=False,
                dug=True, arr_d=np.nan, arr_w=np.nan, arr_track_role="digL", attack_from="left")
    rows = [
        dict(vid=1, clip=10, arr_floor=True, arr_d=7.5, arr_w=1.2, arr_track_role="none", dug=False),
        dict(vid=1, clip=20, arr_d=2.0, arr_w=1.0, arr_track_role="off"),          # 3-D depth used
        dict(vid=2, clip=30, arr_d=5.0, arr_w=7.0, arr_track_role="digR"),         # no depth label
        dict(vid=2, clip=40, arr_track_role="blocker", arr_d=0.5, arr_w=2.0),      # excluded
        dict(vid=3, clip=50, usable=False),
    ]
    return pd.DataFrame([{**base, **r} for r in rows])


def _arr3d() -> pd.DataFrame:
    return pd.DataFrame(dict(vid=[1, 1, 2, 2], clip=[10, 20, 30, 40],
                             quality=["good", "approx", "none", "good"],
                             arr3d_d=[3.0, 6.8, 4.0, 1.0], arr3d_w=[1.0, 2.0, 3.0, 4.0]))


def test_depth_priority_floor_then_3d_then_missing():
    lab = build_labels(_samples(), _arr3d())
    assert len(lab) == 4  # unusable row dropped
    by = lab.set_index("clip")
    assert by.loc[10, "depth_src"] == "floor" and by.loc[10, "depth_d"] == 7.5  # floor beats 3-D
    assert by.loc[20, "depth_src"] == "ball3d" and by.loc[20, "depth"] == "deep"
    assert by.loc[30, "depth_src"] == "missing" and by.loc[30, "depth"] is None
    assert by.loc[40, "depth_src"] == "excluded_block"


def test_role_and_line_cross():
    by = build_labels(_samples(), _arr3d()).set_index("clip")
    assert by.loc[20, "role"] == "front" and by.loc[30, "role"] == "digR" and by.loc[40, "role"] is None
    assert by.loc[10, "linecross"] == "line"   # floor landing straight down the line
    assert by.loc[30, "linecross"] == "cross"  # receiver far across from a left-side hitter
    assert by.loc[10, "miss"] == "deep" and by.loc[20, "miss"] is None


def test_line_cross_is_side_relative_and_excludes_middle():
    lc = line_cross([-2, -2, -2], [8.0, 8.0, 4.5], [6, 6, 6], [8.2, 3.0, 4.5])
    assert list(lc) == ["line", "cross", None]


def test_depth_class_cuts_and_counts():
    assert list(depth_class(np.array([1.0, 4.0, 8.0, np.nan]))) == ["short", "medium", "deep", None]
    c = label_counts(build_labels(_samples(), _arr3d()))
    assert c["depth"]["n"] == 2 and c["role"]["n"] == 2
