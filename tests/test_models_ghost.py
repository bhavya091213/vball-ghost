"""Ghost value function and constrained optimiser (no torch; synthetic contexts)."""

from __future__ import annotations

import numpy as np

from vbghost.models.coverage import ReachKernel
from vbghost.models.ghost import ValueContext, make_constraints, optimise_ghost, value, value_and_grad

KERNEL = ReachKernel(a=2.0, b=-1.0, c=-0.5, e=0.0, leak=0.03)


def _context(n: int = 40, s: int = 200, seed: int = 0) -> tuple[ValueContext, np.ndarray]:
    rng = np.random.default_rng(seed)
    centre = rng.uniform([2.0, 1.0], [8.0, 8.0], size=(n, 1, 2))
    samples = centre + rng.normal(0, 1.2, size=(n, s, 2))
    valid = np.all((samples >= 0) & (samples <= 9), axis=-1).astype(float)
    weight = valid / valid.sum(axis=1, keepdims=True)
    flight = rng.uniform(10, 25, size=(n, s))
    beta = KERNEL.b + KERNEL.c * 15.0 / flight
    ctx = ValueContext(samples, weight, beta, np.full((n, s), 1 - KERNEL.leak), np.zeros((n, 3)),
                       KERNEL.a, valid.mean(axis=1))
    actual = np.stack([rng.normal([5.5, 1.5], 0.7, (n, 2)), rng.normal([7.5, 4.5], 0.7, (n, 2)),
                       rng.normal([5.5, 7.5], 0.7, (n, 2))], axis=1)
    actual[0, 1] = actual[0, 0] + [0.3, 0.2]  # an actual pair closer than the min separation
    return ctx, actual


def test_gradient_matches_finite_differences() -> None:
    ctx, actual = _context(n=5)
    pos = actual[:, None]
    _, g = value_and_grad(ctx, pos)
    eps = 1e-5
    for k in range(3):
        for a in range(2):
            p2 = pos.copy()
            p2[:, :, k, a] += eps
            p1 = pos.copy()
            p1[:, :, k, a] -= eps
            fd = (value_and_grad(ctx, p2, False)[0] - value_and_grad(ctx, p1, False)[0]) / (2 * eps)
            np.testing.assert_allclose(g[:, :, k, a], fd, atol=1e-6)


def test_ghost_respects_constraints_and_never_loses() -> None:
    ctx, actual = _context()
    v_act = value(ctx, actual)
    for radius in (0.5, 1.0, 2.0):
        res = optimise_ghost(ctx, actual, radius, min_sep=1.0, n_starts=4, n_iter=30, seed=1)
        assert np.all(res.v_ghost >= v_act - 1e-12)
        np.testing.assert_allclose(res.v_actual, v_act)
        np.testing.assert_allclose(value(ctx, res.pos), res.v_ghost, atol=1e-12)
        disp = np.linalg.norm(res.pos - actual, axis=-1)
        assert disp.max() <= radius + 1e-3
        con = make_constraints(actual, radius, 1.0)
        assert np.all(res.pos >= con.lo - 1e-3) and np.all(res.pos <= con.hi + 1e-3)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            sep = np.linalg.norm(res.pos[:, i] - res.pos[:, j], axis=-1)
            assert np.all(sep >= np.minimum(1.0, np.linalg.norm(actual[:, i] - actual[:, j], axis=-1)) - 1e-3)
    big = optimise_ghost(ctx, actual, 2.0, n_starts=4, n_iter=30, seed=1)
    small = optimise_ghost(ctx, actual, 0.5, n_starts=4, n_iter=30, seed=1)
    assert (big.v_ghost - v_act).mean() > (small.v_ghost - v_act).mean() > 0


def test_zero_radius_returns_actual_and_missing_rows_are_nan() -> None:
    ctx, actual = _context(n=6)
    actual = actual.copy()
    actual[2, 1, 0] = np.nan
    res = optimise_ghost(ctx, actual, 0.0, n_starts=3, n_iter=5)
    ok = np.arange(6) != 2
    np.testing.assert_allclose(res.pos[ok], actual[ok], atol=1e-9)
    assert np.isnan(res.v_ghost[2]) and np.isnan(value(ctx, actual)[2])
