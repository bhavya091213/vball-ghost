"""Arrival density: grouped-CV held-out log-likelihood beats the KDE baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vbghost.models.arrival import heldout_scores, make_model
from vbghost.models.features import arrival_rows, fit_preprocessor, group_folds, numeric_context
from vbghost.synth import make_samples


def _cv_ll(df, name: str, folds) -> float:  # noqa: ANN001
    u = arrival_rows(df).to_numpy()
    ll = []
    for f, (tr, te) in enumerate(folds):
        assert not set(df["vid"].iloc[tr]) & set(df["vid"].iloc[te])  # grouped by video
        model = make_model(name, seed=f, max_epochs=300).fit(df.iloc[tr[u[tr]]])
        if name == "pool":
            assert model.lam > 0  # the conditional MDN earns weight in the pool
        ll.extend(heldout_scores(model, df.iloc[te[u[te]]])["ll"])
    return float(np.mean(ll))


def test_conditional_models_beat_baselines() -> None:
    df = make_samples(1000, 55, seed=1)
    folds = group_folds(df["vid"].to_numpy(), 3, seed=0)
    scores = {n: _cv_ll(df, n, folds) for n in ("kde_uncond", "kde_zone", "pool")}
    assert scores["pool"] > scores["kde_zone"] > scores["kde_uncond"], scores


def test_preprocessor_fit_on_train_handles_missing() -> None:
    df = make_samples(200, 10, seed=2)
    pre = fit_preprocessor(df.iloc[:100])
    x = pre.transform(df.iloc[100:])
    assert np.isfinite(x).all() and x.shape[1] == pre.n_features
    sparse = df.copy()
    sparse["att_sh_hip_twist"] = np.nan
    sparse["att_sh_hip_twist_n"] = np.nan  # the direction-normalised column takes precedence
    assert "att_sh_hip_twist" in fit_preprocessor(sparse).dropped


def test_numeric_context_direction_normalises_real_schema() -> None:
    df = pd.DataFrame({
        "attack_from": pd.array(["left", "right", None], dtype="string"),
        "set_vx": [0.01, 0.01, 0.01],
        "att_sh_hip_twist": [5.0, 5.0, 5.0], "att_sh_hip_twist_n": [5.0, -5.0, np.nan],
        "att_arm_side": pd.array(["R", "", None], dtype="string"),
    })
    ctx = numeric_context(df)
    assert ctx["set_vx"].tolist() == [0.01, -0.01, 0.01]
    np.testing.assert_array_equal(ctx["att_sh_hip_twist"].to_numpy(), [5.0, -5.0, np.nan])
    np.testing.assert_array_equal(ctx["att_arm_side"].to_numpy(), [1.0, np.nan, np.nan])


def test_arrival_rows_excludes_block_and_attacker_side_and_handles_na() -> None:
    df = pd.DataFrame({
        "arr_quality": pd.array(["good", "approx", "good", None, "good"], dtype="string"),
        "arr_d": [3.0, 4.0, -1.0, 2.0, 5.0], "arr_w": [3.0, 4.0, 4.0, 2.0, 5.0],
        "arr_track_role": pd.array(["digL", "blocker", "attacker_side", "none", None], dtype="string"),
    })
    assert arrival_rows(df).tolist() == [True, False, False, False, True]


def test_mdn_is_deterministic_given_seed() -> None:
    df = make_samples(300, 15, seed=4)
    df = df[arrival_rows(df)]
    a = make_model("mdn", seed=3, max_epochs=60).fit(df).sample(df.iloc[:5], 10, seed=1)
    b = make_model("mdn", seed=3, max_epochs=60).fit(df).sample(df.iloc[:5], 10, seed=1)
    np.testing.assert_allclose(a, b)
