"""End-to-end cross-fitted run on a small synthetic set (fast settings)."""

from __future__ import annotations

import numpy as np
import pytest

from vbghost.models.pipeline import PipelineConfig, run
from vbghost.synth import make_samples

CFG = PipelineConfig(n_folds=3, arrival_models=("kde_uncond", "kde_zone"), n_samples=96,
                     radii=(1.0, 2.0), n_boot=60, n_iter=25, n_starts=4,
                     imitation_candidates=("role_mean", "ridge"))


@pytest.fixture(scope="module")
def result() -> tuple:
    return run(make_samples(500, 30, seed=5), CFG, say=lambda s: None)


def test_honest_improvement_positive_but_not_above_naive(result) -> None:  # noqa: ANN001
    _, m, _ = result
    for r in ("1.0", "2.0"):
        honest = m["improvement"][r]["honest"]["mean_pp"]["est"]
        naive = m["improvement"][r]["naive"]["mean_pp"]["est"]
        assert 0 < honest <= naive, (r, honest, naive)


def test_controls_and_leak_sensitivity(result) -> None:  # noqa: ANN001
    _, m, _ = result
    c = m["controls"]
    main = m["improvement"]["1.0"]["honest"]["mean_pp"]["est"]
    sa = c["shuffled_all"]
    assert sa["by_R"]["1.0"]["honest"]["mean_pp"]["est"] < 0.5 * main
    k = sa["kernel_score_mean"]
    assert abs(k["b"] + k["c"]) < abs(m["final_kernel_dug"]["b"] + m["final_kernel_dug"]["c"])
    assert {"arrival_permuted", "kde_uncond", "leak_sensitivity"} <= set(c)
    for name in ("arrival_permuted", "kde_uncond"):
        assert {"honest", "realised_all", "ghost_minus_imitation"} <= set(c[name]["by_R"]["1.0"])
    leak = c["leak_sensitivity"]
    assert leak["zero"]["kernel_score_mean"]["leak"] < 1e-6
    assert leak["old"]["kernel_score_mean"]["leak"] <= 0.3776


def test_new_checks_present(result) -> None:  # noqa: ANN001
    _, m, _ = result
    ra = m["realised_arrival"]
    assert ra["n_all"] > 0 and ra["n_independent"] <= ra["n_all"]
    assert "mean_pp" in ra["by_R"]["1.0"]["all"]
    assert set(m["ghost_minus_imitation"]) == {"1.0", "2.0"}
    assert -1 <= m["shrinkage"]["1.0"]["pooled"] <= 1
    assert 0 <= m["radius_cap"]["1.0"]["share_at_cap"] <= 1
    rc = m["value_recalibrated"]
    assert {"raw", "isotonic", "platt"} <= set(rc) and "brier_skill" in rc["raw"]
    assert len(m["fold_kernels"]["score"]) == CFG.n_folds


def test_per_row_outputs(result) -> None:  # noqa: ANN001
    ghosts, m, final = result
    assert len(ghosts) == 500
    ok = ghosts["V_actual_opt"].notna()
    assert (ghosts.loc[ok, "V_ghost_naive_2.0"] >= ghosts.loc[ok, "V_actual_opt"] - 1e-12).all()
    disp = np.hypot(ghosts["digL_dd_1.0"], ghosts["digL_dw_1.0"])
    assert disp.max() <= 1.0 + 1e-3
    assert {"arrival", "kernel_dug", "flight", "imitation"} <= set(final)
    assert m["value_validation"]["n"] > 0 and "auc" in m["value_validation"]
    for k in "LMR":
        assert {f"dig{k}_d", f"dig{k}_w", f"dig{k}_d_ghost_1.0", f"dig{k}_w_ghost_1.0"} <= set(ghosts.columns)
    assert m["kernel_source"] in ("fit", "prior")


def test_small_real_schema_run_degrades_to_prior() -> None:
    """~100 rows, nullable dug mostly NA, unusable rows, string dtypes: completes on the prior."""
    import pandas as pd

    df = make_samples(110, 6, seed=3)
    rng = np.random.default_rng(0)
    dug = pd.array(df["dug"].astype(bool).to_numpy(), dtype="boolean")
    dug[rng.random(len(df)) < 0.75] = pd.NA
    df = df.assign(dug=dug, attack_from=df["attack_from"].astype("string"),
                   arr_quality=df["arr_quality"].astype("string"),
                   usable=pd.array(np.arange(len(df)) >= 10, dtype="boolean"))
    ghosts, m, _ = run(df, CFG, say=lambda s: None)
    assert len(ghosts) == 100
    assert m["kernel_source"] == "prior" and "kernel_prior_params" in m
    assert np.isfinite(ghosts["V_ghost_1.0"]).all()
