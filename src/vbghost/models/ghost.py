"""Value function of a defensive configuration and the constrained VALUE GHOST optimiser.

    V(P | context) = E_{a ~ p(a | context), a in court} [1 - (1-leak) prod_k (1 - q(|a - p_k|, flight(a)))]

The product runs over the three diggers (free) and the fixed off-blockers. Arrival mass
that lands out of court is NOT diggable-relevant: V is conditional on an in-court arrival
and ``p_in_court`` is reported alongside. Blocked balls never enter (the arrival model is
fit on balls that passed the block). Expectations use common random numbers (one sample
set per row), so V is a smooth, deterministic function of positions.

Optimiser: vectorised multi-start projected gradient ascent with best-so-far tracking.
Constraints: each digger within R m of its actual position, inside the defending half
(box widened to include the actual position), pairwise separation >= min(sep, actual
separation), so the actual configuration is always feasible and V_ghost >= V_actual under
the optimising model by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from vbghost.models.coverage import F0, FlightModel, ReachKernel, in_court
from vbghost.models.features import digger_speed, off_positions

HALF_LO = np.array([0.0, 0.0])
HALF_HI = np.array([9.0, 9.0])
PAIRS = ((0, 1), (0, 2), (1, 2))


@dataclass(frozen=True)
class ValueContext:
    samples: np.ndarray  # [N,S,2]
    weight: np.ndarray  # [N,S] 1 if in court else 0, normalised per row
    beta: np.ndarray  # [N,S] distance slope b + c*F0/flight
    off_surv: np.ndarray  # [N,S] (1-leak) * prod_j (1 - q_off_j)
    speed_term: np.ndarray  # [N,3] e * speed_z per digger
    a: float
    p_in_court: np.ndarray  # [N]


def build_context(df: pd.DataFrame, arrival_model, kernel: ReachKernel,  # noqa: ANN001
                  flight_model: FlightModel, n_samples: int, seed: int) -> ValueContext:
    samples = arrival_model.sample(df, n_samples, seed)
    valid = in_court(samples).astype(float)
    p_in = valid.mean(axis=1)
    weight = valid / np.maximum(valid.sum(axis=1, keepdims=True), 1.0)
    flight = flight_model.predict(FlightModel.attacker(df), samples)
    beta = kernel.b + kernel.c * F0 / flight
    off = off_positions(df)
    surv = np.full(samples.shape[:2], 1.0 - kernel.leak)
    for j in range(off.shape[1]):
        r = np.hypot(*(samples - off[:, None, j, :]).swapaxes(0, -1)).T
        q = np.where(np.isnan(r), 0.0, expit(kernel.a + np.nan_to_num(r, nan=99.0) * beta))
        surv = surv * (1.0 - q)
    sz = kernel.speed_z(digger_speed(df)) if kernel.e != 0 else np.zeros((len(df), 3))
    return ValueContext(samples, weight, beta, surv, kernel.e * sz, kernel.a, p_in)


def value_and_grad(ctx: ValueContext, pos: np.ndarray, grad: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """pos [N,M,3,2] -> V [N,M], dV/dpos [N,M,3,2]."""
    diff = pos[:, :, None, :, :] - ctx.samples[:, None, :, None, :]  # [N,M,S,3,2]
    r = np.sqrt((diff**2).sum(-1) + 1e-12)  # [N,M,S,3]
    beta = ctx.beta[:, None, :, None]
    q = expit(ctx.a + r * beta + ctx.speed_term[:, None, None, :])
    surv_k = 1.0 - q
    surv = surv_k.prod(-1) * ctx.off_surv[:, None, :]  # [N,M,S]
    w = ctx.weight[:, None, :]
    v = (w * (1.0 - surv)).sum(-1)
    if not grad:
        return v, None
    others = np.stack([surv_k[..., [1, 2]].prod(-1), surv_k[..., [0, 2]].prod(-1),
                       surv_k[..., [0, 1]].prod(-1)], axis=-1) * ctx.off_surv[:, None, :, None]
    dq_dr = q * surv_k * beta
    coef = w[..., None] * others * dq_dr / r  # [N,M,S,3]
    g = (coef[..., None] * diff).sum(2)  # [N,M,3,2]
    return v, g


def value(ctx: ValueContext, pos: np.ndarray) -> np.ndarray:
    """pos [N,3,2] -> V [N] (NaN where a digger position is missing)."""
    bad = np.isnan(pos).any(axis=(1, 2))
    v, _ = value_and_grad(ctx, np.nan_to_num(pos)[:, None], grad=False)
    return np.where(bad, np.nan, v[:, 0])


@dataclass(frozen=True)
class Constraints:
    anchor: np.ndarray  # [N,3,2] actual positions
    radius: float
    lo: np.ndarray  # [N,3,2]
    hi: np.ndarray  # [N,3,2]
    sep: np.ndarray  # [N,3] per pair, PAIRS order


def make_constraints(actual: np.ndarray, radius: float, min_sep: float) -> Constraints:
    lo = np.minimum(HALF_LO, actual)
    hi = np.maximum(HALF_HI, actual)
    sep = np.stack([np.minimum(min_sep, np.hypot(*(actual[:, i] - actual[:, j]).T)) for i, j in PAIRS], axis=1)
    return Constraints(actual, radius, lo, hi, sep)


def project(pos: np.ndarray, con: Constraints, n_rounds: int = 6) -> np.ndarray:
    """Approximate projection of pos [N,M,3,2] onto the feasible set (alternating)."""
    anc, lo, hi = con.anchor[:, None], con.lo[:, None], con.hi[:, None]
    p = pos.copy()
    for _ in range(n_rounds):
        for pair_i, (i, j) in enumerate(PAIRS):
            d = p[:, :, i] - p[:, :, j]
            dist = np.hypot(d[..., 0], d[..., 1])[..., None]
            need = con.sep[:, None, pair_i, None]
            push = np.where(dist < need, (need - dist) / 2.0 + 1e-6, 0.0)
            u = np.where(dist > 1e-9, d / np.maximum(dist, 1e-9), np.array([0.0, 1.0]))
            p[:, :, i] = p[:, :, i] + push * u
            p[:, :, j] = p[:, :, j] - push * u
        off = p - anc
        norm = np.hypot(off[..., 0], off[..., 1])[..., None]
        p = anc + off * np.minimum(1.0, con.radius / np.maximum(norm, 1e-12))
        p = np.clip(p, lo, hi)
    return p


def feasible(pos: np.ndarray, con: Constraints, tol: float = 1e-3) -> np.ndarray:
    """pos [N,M,3,2] -> bool [N,M]."""
    disk = (np.linalg.norm(pos - con.anchor[:, None], axis=-1) <= con.radius + tol).all(-1)
    box = ((pos >= con.lo[:, None] - tol) & (pos <= con.hi[:, None] + tol)).all(axis=(-1, -2))
    sep = np.ones(pos.shape[:2], dtype=bool)
    for pair_i, (i, j) in enumerate(PAIRS):
        dist = np.hypot(*(pos[:, :, i] - pos[:, :, j]).swapaxes(0, -1)).T
        sep &= dist >= con.sep[:, None, pair_i] - tol
    return disk & box & sep


@dataclass(frozen=True)
class GhostResult:
    pos: np.ndarray  # [N,3,2]
    v_ghost: np.ndarray  # [N] under the optimising context
    v_actual: np.ndarray  # [N] under the optimising context


def optimise_ghost(ctx: ValueContext, actual: np.ndarray, radius: float, min_sep: float = 1.0,
                   n_starts: int = 5, n_iter: int = 40, seed: int = 0, chunk: int = 128) -> GhostResult:
    """Multi-start projected gradient ascent. Rows with missing diggers return NaN."""
    ok = ~np.isnan(actual).any(axis=(1, 2))
    n = len(actual)
    out_pos = np.full((n, 3, 2), np.nan)
    out_vg, out_va = np.full(n, np.nan), np.full(n, np.nan)
    rng = np.random.default_rng(seed)
    idx_all = np.flatnonzero(ok)
    for start in range(0, len(idx_all), chunk):
        idx = idx_all[start:start + chunk]
        sub = ValueContext(ctx.samples[idx], ctx.weight[idx], ctx.beta[idx], ctx.off_surv[idx],
                           ctx.speed_term[idx], ctx.a, ctx.p_in_court[idx])
        con = make_constraints(actual[idx], radius, min_sep)
        res = _optimise_chunk(sub, con, n_starts, n_iter, rng)
        out_pos[idx], out_vg[idx], out_va[idx] = res
    return GhostResult(out_pos, out_vg, out_va)


def _optimise_chunk(ctx: ValueContext, con: Constraints, n_starts: int, n_iter: int,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(con.anchor)
    ang = rng.uniform(0, 2 * np.pi, (n, n_starts - 1, 3))
    rad = con.radius * np.sqrt(rng.uniform(0, 1, (n, n_starts - 1, 3)))
    jitter = np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=-1)
    starts = np.concatenate([con.anchor[:, None], project(con.anchor[:, None] + jitter, con)], axis=1)
    v_act, _ = value_and_grad(ctx, con.anchor[:, None], grad=False)
    best_pos = np.repeat(con.anchor[:, None], n_starts, axis=1)
    best_v = np.repeat(v_act, n_starts, axis=1)
    p = starts
    for t in range(n_iter):
        v, g = value_and_grad(ctx, p)
        ok = feasible(p, con) & (v > best_v)
        best_v = np.where(ok, v, best_v)
        best_pos = np.where(ok[..., None, None], p, best_pos)
        gmax = np.max(np.hypot(g[..., 0], g[..., 1]), axis=-1)[..., None, None]
        step = max(con.radius, 0.25) * 0.25 * (0.93**t)
        p = project(p + step * g / np.maximum(gmax, 1e-12), con)
    v, _ = value_and_grad(ctx, p, grad=False)
    ok = feasible(p, con) & (v > best_v)
    best_v = np.where(ok, v, best_v)
    best_pos = np.where(ok[..., None, None], p, best_pos)
    k = np.argmax(best_v, axis=1)
    rows = np.arange(n)
    return best_pos[rows, k], best_v[rows, k], v_act[:, 0]
