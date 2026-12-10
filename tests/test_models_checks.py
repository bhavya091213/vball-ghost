"""Unit tests for the realised-arrival / shrinkage / recalibration checks and leak bounds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vbghost.models import checks as ck
from vbghost.models.coverage import fit_flight, fit_kernel, kernel_data, predict_kernel, realised_data, realised_p
from vbghost.models.features import digger_positions
from vbghost.models.robustness import bootstrap_videos
from vbghost.synth import make_samples


def test_independent_arrivals_flags_floor_or_untracked() -> None:
    df = pd.DataFrame({"arr_floor": pd.array([True, False, False, pd.NA], dtype="boolean"),
                       "arr_track_role": ["digL", "digM", "none", "off"]})
    assert ck.independent_arrivals(df).tolist() == [True, False, True, False]


def test_radius_cap_and_shrinkage() -> None:
    actual = np.zeros((4, 3, 2))
    ghost = actual.copy()
    ghost[:2, :, 0] = 1.0  # rows 0-1 move 1 m (at cap), rows 2-3 do not move
    cap = ck.radius_cap({"ghost_1.0": ghost}, actual, (1.0,))["1.0"]
    assert cap["share_at_cap"] == pytest.approx(0.5) and cap["share_unmoved"] == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    role_mean = rng.normal(size=(50, 3, 2))
    sh = ck.shrinkage({"ghost_1.0": 0.5 * role_mean}, np.zeros((50, 3, 2)), role_mean, (1.0,))
    assert sh["1.0"]["pooled"] == pytest.approx(1.0)


def test_recalibration_beats_miscalibrated_raw() -> None:
    rng = np.random.default_rng(1)
    n = 600
    p_true = rng.uniform(0.6, 0.99, n)
    y = (rng.random(n) < p_true).astype(float)
    v = p_true - 0.25  # systematically too low
    groups = np.repeat(np.arange(30), n // 30)
    folds = [(np.flatnonzero(groups % 3 != f), np.flatnonzero(groups % 3 == f)) for f in range(3)]
    out = ck.recalibrate(v, y, folds, groups, 50, 0)
    assert out["platt"]["brier"]["est"] < out["raw"]["brier"]["est"]
    assert out["isotonic"]["brier"]["est"] < out["raw"]["brier"]["est"]
    assert out["raw"]["brier_skill"] < 0


def test_leak_modes_respect_bounds() -> None:
    df = make_samples(400, 20, seed=2)
    fl = fit_flight(df)
    data = kernel_data(df, fl, "dug")[0]
    assert fit_kernel(data, leak_mode="zero").leak < 1e-9
    assert fit_kernel(data, leak_mode="old").leak <= 0.3776
    assert 0 < fit_kernel(data, leak_mode="free").leak < 0.9
    with pytest.raises(ValueError):
        fit_kernel(data, leak_mode="nope")


def test_realised_p_matches_kernel_on_actual_positions() -> None:
    df = make_samples(300, 15, seed=4)
    fl = fit_flight(df)
    data, mask = kernel_data(df, fl, "dug")
    k = fit_kernel(data)
    p = realised_p(k, fl, df, digger_positions(df))
    np.testing.assert_allclose(p[mask], predict_kernel(k, data))
    assert realised_data(df, fl, digger_positions(df))[1].sum() >= mask.sum()


def test_bootstrap_videos_keeps_whole_videos() -> None:
    df = make_samples(200, 10, seed=1)
    bs = bootstrap_videos(df, 3)
    sizes = df.groupby("vid").size()
    for v, n in bs.groupby("vid").size().items():
        assert n % sizes[v] == 0
