from __future__ import annotations

import numpy as np
import pandas as pd

from vbghost.analysis.features import build_frame, pose_from_kpts, side_sign, usable_columns
from vbghost.analysis.stats import bh_adjust, cluster_bootstrap_mean, label


def test_bh_matches_reference() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = bh_adjust(p)
    # reference: sorted p 0.005,0.01,0.03,0.04 -> 0.02,0.02,0.04,0.04
    np.testing.assert_allclose(q[:4], [0.02, 0.04, 0.04, 0.02])
    assert np.isnan(q[4])


def test_cluster_bootstrap_ci_widens_with_cluster_effect() -> None:
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 20)
    iid = rng.normal(0.0, 1.0, len(g))
    clustered = iid + rng.normal(0, 1.0, 30)[g]
    a = cluster_bootstrap_mean(iid, g)
    b = cluster_bootstrap_mean(clustered, g)
    assert (b.hi - b.lo) > 1.5 * (a.hi - a.lo)
    assert a.n == 600 and a.n_vid == 30


def test_labels() -> None:
    assert label(0.01, 0.001, 0.1, 0.5) == "robust"
    assert label(0.2, 0.04, 0.1, 0.5) == "suggestive"
    assert label(0.01, 0.001, -0.1, 0.5) == "suggestive"  # CI crosses 0 -> not robust
    assert label(0.9, 0.5, -1, 1) == "none"


def test_cross_target_is_side_invariant() -> None:
    # left-side attacker at w=1 hitting to w=6 and right-side attacker at w=8 hitting
    # to w=3 are both 5 m cross-court; a line shot is ~0; middle attack -> NaN
    df = pd.DataFrame({"vid": [0, 0, 0, 0], "att_w": [1.0, 8.0, 1.0, 4.6],
                       "arr_w": [6.0, 3.0, 0.8, 7.0], "att_d": -2.0, "arr_d": 5.0,
                       "attack_from": ["l_spike", "r_spike", "l_spike", "l_spike"]})
    f = build_frame(df)
    np.testing.assert_allclose(f["cross_m"].to_numpy()[:3], [5.0, 5.0, -0.2])
    assert np.isnan(f["cross_m"].iloc[3])
    np.testing.assert_array_equal(side_sign(np.array([1.0, 8.0])), [1.0, -1.0])
    assert list(df.columns) == ["vid", "att_w", "arr_w", "att_d", "arr_d", "attack_from"]


def test_usable_columns_skips_mostly_nan() -> None:
    df = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [np.nan, np.nan, np.nan, 1.0], "c": 1.0})
    keep, skipped = usable_columns(df, ["a", "b", "c", "d"])
    assert keep == ["a"]
    assert "NaN" in skipped["b"] and skipped["c"] == "constant" and skipped["d"] == "column missing"


def test_pose_angles_from_keypoints() -> None:
    k = np.zeros((1, 17, 3))
    k[..., 2] = 1.0
    k[0, 5, :2], k[0, 6, :2] = [0.4, 0.3], [0.6, 0.3 + 0.2 * np.tan(np.radians(20))]
    k[0, 11, :2], k[0, 12, :2] = [0.4, 0.6], [0.6, 0.6]
    k[0, 8, :2], k[0, 10, :2] = [0.6, 0.1], [0.6, -0.1]  # right arm straight up
    k[0, 7, :2], k[0, 9, :2] = [0.4, 0.45], [0.4, 0.6]
    p = pose_from_kpts(k)
    assert abs(p["sh_ang"][0] - 20) < 1e-6 and abs(p["twist"][0] - 20) < 1e-6
    assert abs(p["elbow"][0] - 180) < 1.0
