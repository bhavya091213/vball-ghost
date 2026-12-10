"""Reach kernel recovers the synthetic ground-truth decay."""

from __future__ import annotations

import numpy as np
import pytest

from vbghost.models.coverage import calibration_table, fit_flight, fit_kernel, kernel_data, predict_kernel
from vbghost.synth import TRUE_KERNEL, kernel_q, make_samples


@pytest.fixture(scope="module")
def clean() -> object:
    return make_samples(2500, 60, seed=11, label_flip=0.0, arr_noise=0.3)


def test_kernel_recovers_true_decay(clean) -> None:  # noqa: ANN001
    flight_model = fit_flight(clean)
    data, _ = kernel_data(clean, flight_model, "dug")
    k = fit_kernel(data, "dug", use_speed=False)
    r = np.linspace(0, 4, 41)
    for fl in (10.0, 15.0, 25.0):
        fitted = k.q(r, np.full_like(r, fl))
        truth = kernel_q(r, np.full_like(r, fl))
        assert np.max(np.abs(fitted - truth)) < 0.12, (fl, k)
        assert np.all(np.diff(fitted) <= 1e-12)  # monotone decreasing in distance
    r50_true = -TRUE_KERNEL.a / (TRUE_KERNEL.b + TRUE_KERNEL.c)
    r50 = -k.a / (k.b + k.c)
    assert abs(r50 - r50_true) < 0.3
    assert k.b <= 0 and k.c <= 0


def test_kernel_predictions_are_calibrated(clean) -> None:  # noqa: ANN001
    fm = fit_flight(clean)
    data, _ = kernel_data(clean, fm, "dug")
    p = predict_kernel(fit_kernel(data, "dug"), data)
    table = calibration_table(p, data.y, n_bins=5)
    assert len(table) == 5
    assert max(abs(b["p_mean"] - b["obs_rate"]) for b in table) < 0.1


def test_small_or_one_class_data_falls_back_to_prior(clean) -> None:  # noqa: ANN001
    from dataclasses import replace

    from vbghost.models.coverage import PRIOR_KERNEL_PARAMS

    data, _ = kernel_data(clean, fit_flight(clean), "dug")
    idx = np.arange(23)
    small = replace(data, **{f: getattr(data, f)[idx] for f in ("pos", "pts", "flight", "speed", "y", "w", "vid")})
    k = fit_kernel(small, "dug")
    assert k.source == "prior" and k.n_train == 23
    assert (k.a, k.b, k.c, k.leak) == tuple(PRIOR_KERNEL_PARAMS[p] for p in ("a", "b", "c", "leak"))
    one_class = replace(data, y=np.ones_like(data.y))
    assert fit_kernel(one_class, "dug").source == "prior"
    q = k.q(np.array([0.0, 2.5, 4.0]), np.full(3, 15.0))
    assert q[0] > 0.9 and abs(q[1] - 0.5) < 0.02 and q[2] < 0.25
    assert fit_kernel(data, "dug", use_speed=False).source == "fit"
