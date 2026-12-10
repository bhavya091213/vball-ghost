"""Reach kernel: probability that a defender at distance r from the arrival point digs it.

Model (noisy-OR over all non-blocking defenders on court, plus a leak term: the dig
probability no modelled defender accounts for. It is fit, not assumed small; see
``LEAK_LOGIT_BOUNDS`` for the free / v1-bound / zero variants):

    logit q_k = a + r_k * (b + c * F0 / flight) + e * speed_k,     b <= 0, c <= 0
    P(dug)    = 1 - (1 - leak) * prod_k (1 - q_k)

The sign bounds make q monotone decreasing in distance for every flight time, and a
shorter flight makes the decay steeper. Flight time enters as ``flight_hat``, predicted
from the attacker-to-arrival distance (``FlightModel``) rather than the observed
``flight_frames``, because the observed value is truncated at the touch for dug balls
(outcome leakage) and is unknown for hypothetical arrival samples.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from vbghost.models.features import (
    arrival_rows, digger_positions, digger_speed, off_positions, quality_weights,
)

log = logging.getLogger(__name__)
F0 = 15.0
FLIGHT_CLIP = (5.0, 60.0)
DEFAULT_ATT = np.array([-1.0, 4.5])
COURT = (0.0, 9.0)


@dataclass(frozen=True)
class FlightModel:
    """flight_hat = a0 + a1 * |arrival - attacker| (frames), fit by least squares."""

    a0: float = 2.0
    a1: float = 1.8

    @staticmethod
    def attacker(df: pd.DataFrame) -> np.ndarray:
        att = df[["att_d", "att_w"]].to_numpy(dtype=float)
        return np.where(np.isnan(att), DEFAULT_ATT, att)

    def predict(self, att: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """att [N,2]; pts [N,2] or [N,S,2] -> flight [N] or [N,S]."""
        a = att if pts.ndim == 2 else att[:, None, :]
        dist = np.hypot(*(pts - a).swapaxes(0, -1))
        return np.clip(self.a0 + self.a1 * dist.swapaxes(0, -1), *FLIGHT_CLIP)


def fit_flight(df: pd.DataFrame) -> FlightModel:
    m = arrival_rows(df) & df["flight_frames"].notna() & (df["flight_frames"] > 0)
    if m.sum() < 20:
        return FlightModel()
    sub = df[m]
    dist = np.hypot(*(sub[["arr_d", "arr_w"]].to_numpy(float) - FlightModel.attacker(sub)).T)
    a1, a0 = np.polyfit(dist, sub["flight_frames"].to_numpy(float), 1)
    return FlightModel(float(a0), float(max(a1, 0.1)))


def in_court(pts: np.ndarray, margin: float = 0.0) -> np.ndarray:
    lo, hi = COURT[0] - margin, COURT[1] + margin
    return np.all((pts >= lo) & (pts <= hi), axis=-1)


@dataclass(frozen=True)
class ReachKernel:
    a: float
    b: float
    c: float
    e: float
    leak: float
    speed_median: float = 0.0
    speed_scale: float = 1.0
    target: str = "dug"
    n_train: int = 0
    source: str = "fit"  # "fit" (penalised ML) or "prior" (PRIOR_KERNEL, too little data)

    def logit_q(self, r: np.ndarray, flight: np.ndarray, speed_z: np.ndarray | float = 0.0) -> np.ndarray:
        return self.a + r * (self.b + self.c * F0 / flight) + self.e * speed_z

    def q(self, r: np.ndarray, flight: np.ndarray, speed_z: np.ndarray | float = 0.0) -> np.ndarray:
        return expit(self.logit_q(r, flight, speed_z))

    def speed_z(self, speed: np.ndarray) -> np.ndarray:
        s = np.where(np.isnan(speed), self.speed_median, speed)
        return (s - self.speed_median) / self.speed_scale

    def p_dig(self, pos: np.ndarray, pts: np.ndarray, flight: np.ndarray, speed_z: np.ndarray) -> np.ndarray:
        """pos [N,K,2] (NaN = absent), pts [N,2], flight [N], speed_z [N,K] -> P(dug) [N]."""
        r = np.hypot(*(pos - pts[:, None, :]).swapaxes(0, -1)).T
        q = np.where(np.isnan(r), 0.0, self.q(np.nan_to_num(r, nan=99.0), flight[:, None], speed_z))
        return 1.0 - (1.0 - self.leak) * np.prod(1.0 - q, axis=1)


@dataclass(frozen=True)
class KernelData:
    pos: np.ndarray  # [N, K, 2] diggers then off defenders
    pts: np.ndarray  # [N, 2] observed arrival
    flight: np.ndarray  # [N]
    speed: np.ndarray  # [N, K] raw speed (NaN for off defenders / missing)
    y: np.ndarray  # [N] 0/1
    w: np.ndarray  # [N]
    vid: np.ndarray  # [N]


def kernel_data(df: pd.DataFrame, flight_model: FlightModel, target: str = "dug") -> tuple[KernelData, np.ndarray]:
    """Rows with a labelled, in-court, non-blocked arrival. Returns data and the row mask."""
    pts_all = df[["arr_d", "arr_w"]].to_numpy(float)
    mask = (arrival_rows(df) & pd.Series(in_court(pts_all, 0.3), index=df.index)
            & df[target].notna()).to_numpy()
    sub = df[mask]
    pos = np.concatenate([digger_positions(sub), off_positions(sub)], axis=1)
    speed = np.concatenate([digger_speed(sub), np.full((len(sub), pos.shape[1] - 3), np.nan)], axis=1)
    pts = pts_all[mask]
    w = quality_weights(sub)
    return KernelData(pos, pts, flight_model.predict(FlightModel.attacker(sub), pts), speed,
                      sub[target].astype(float).to_numpy(), w, sub["vid"].to_numpy()), mask


MIN_KERNEL_ROWS = 30
MIN_KERNEL_MINORITY = 5
# Prior reach kernel used when there are too few labelled rows to fit one.
# logit q = a + r * (b + c * F0 / flight): q(r=0) ~ 0.92; at the reference flight time
# (F0 = 15 frames ~ 0.5-0.6 s at 25-30 fps) the slope is -1.0 per metre, so q = 0.5 at
# ~2.5 m and ~0.18 at 4 m; at an 8-frame flight q = 0.5 at ~1.85 m. These match the
# commonly quoted defensive range of ~2-3 m lateral coverage for a ready digger
# against a ~0.5 s spike flight (reaction ~0.25-0.3 s, lateral speed ~3-4 m/s).
PRIOR_KERNEL_PARAMS = {"a": 2.5, "b": -0.6, "c": -0.4, "e": 0.0, "leak": 0.03}


def prior_kernel(target: str = "dug", n_train: int = 0) -> ReachKernel:
    """Documented literature-plausible prior kernel (``source='prior'``)."""
    return ReachKernel(**PRIOR_KERNEL_PARAMS, target=target, n_train=n_train, source="prior")


# leak modes: "free" lets leak range over (1e-4, 0.9); "old" is the v1 bound (0.0009, 0.3775)
# that the fit pinned at; "zero" fixes leak at ~0 (sensitivity check).
LEAK_LOGIT_BOUNDS = {"free": (-9.2, 2.197), "old": (-7.0, -0.5), "zero": (-30.0, -30.0)}


def fit_kernel(data: KernelData, target: str = "dug", use_speed: bool | None = None,
               l2: float = 1e-2, leak_mode: str = "free") -> ReachKernel:
    """Penalised maximum likelihood with sign bounds (L-BFGS-B).

    Falls back to :func:`prior_kernel` when there are fewer than ``MIN_KERNEL_ROWS``
    labelled rows or fewer than ``MIN_KERNEL_MINORITY`` rows of the minority class.
    """
    n = len(data.y)
    minority = int(min((data.y == 1).sum(), (data.y == 0).sum())) if n else 0
    if n < MIN_KERNEL_ROWS or minority < MIN_KERNEL_MINORITY:
        log.warning("reach kernel (%s): %d rows, minority class %d -> prior kernel", target, n, minority)
        return prior_kernel(target, n)
    digger_speed_cov = float(np.isfinite(data.speed[:, :3]).mean())
    use_speed = digger_speed_cov >= 0.5 if use_speed is None else use_speed
    sp = data.speed[:, :3]
    med = float(np.nanmedian(sp)) if np.isfinite(sp).any() else 0.0
    scale = float(np.nanstd(sp)) if np.isfinite(sp).sum() > 2 else 1.0
    base = ReachKernel(0, 0, 0, 0, 0, med, scale if scale > 1e-9 else 1.0, target, len(data.y))
    sz = base.speed_z(data.speed) if use_speed else np.zeros_like(data.speed)
    sz = np.where(np.isnan(data.pos[..., 0]), 0.0, sz)
    wn = data.w / data.w.sum()

    def nll(theta: np.ndarray) -> float:
        k = ReachKernel(theta[0], theta[1], theta[2], theta[3], float(expit(theta[4])), med, base.speed_scale)
        p = np.clip(k.p_dig(data.pos, data.pts, data.flight, sz), 1e-6, 1 - 1e-6)
        ll = (wn * (data.y * np.log(p) + (1 - data.y) * np.log(1 - p))).sum()
        return float(-ll + l2 * (theta[1] ** 2 + theta[2] ** 2 + theta[3] ** 2) / len(data.y) * 10)

    if leak_mode not in LEAK_LOGIT_BOUNDS:
        raise ValueError(f"unknown leak_mode {leak_mode!r}; expected one of {sorted(LEAK_LOGIT_BOUNDS)}")
    lb = LEAK_LOGIT_BOUNDS[leak_mode]
    bounds = [(-6, 8), (-6, 0), (-6, 0), (-3, 3) if use_speed else (0, 0), lb]
    best = None
    for x0 in ([1.5, -1.0, -0.3, 0.0, -3.0], [0.5, -0.4, -0.1, 0.0, -1.0], [3.0, -2.0, -0.5, 0.0, 0.0]):
        x0[3] = 0.0
        x0[4] = float(np.clip(x0[4], *lb))
        res = minimize(nll, np.array(x0), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    t = best.x
    return ReachKernel(float(t[0]), float(t[1]), float(t[2]), float(t[3]), float(expit(t[4])),
                       med, base.speed_scale, target, len(data.y))


def predict_kernel(kernel: ReachKernel, data: KernelData) -> np.ndarray:
    sz = kernel.speed_z(data.speed) if kernel.e != 0 else np.zeros_like(data.speed)
    sz = np.where(np.isnan(data.pos[..., 0]), 0.0, sz)
    return kernel.p_dig(data.pos, data.pts, data.flight, sz)


def realised_data(df: pd.DataFrame, flight_model: FlightModel, digger_pos: np.ndarray) -> tuple[KernelData, np.ndarray]:
    """Like :func:`kernel_data` but for EVERY in-court arrival (no label needed) and with the
    three digger positions replaced by ``digger_pos`` [N,3,2] (e.g. a ghost)."""
    pts_all = df[["arr_d", "arr_w"]].to_numpy(float)
    mask = (arrival_rows(df).to_numpy() & in_court(pts_all, 0.3)
            & ~np.isnan(digger_pos).any(axis=(1, 2)))
    sub = df[mask]
    pos = np.concatenate([digger_pos[mask], off_positions(sub)], axis=1)
    speed = np.concatenate([digger_speed(sub), np.full((len(sub), pos.shape[1] - 3), np.nan)], axis=1)
    pts = pts_all[mask]
    y = sub["dug"].astype(float).to_numpy() if "dug" in sub.columns else np.full(len(sub), np.nan)
    return KernelData(pos, pts, flight_model.predict(FlightModel.attacker(sub), pts), speed, y,
                      quality_weights(sub), sub["vid"].to_numpy()), mask


def realised_p(kernel: ReachKernel, flight_model: FlightModel, df: pd.DataFrame,
               digger_pos: np.ndarray) -> np.ndarray:
    """P(dug) at the OBSERVED arrival point for the given digger positions; NaN off-mask."""
    out = np.full(len(df), np.nan)
    data, mask = realised_data(df, flight_model, digger_pos)
    if mask.any():
        out[mask] = predict_kernel(kernel, data)
    return out


def calibration_table(p: np.ndarray, y: np.ndarray, n_bins: int = 5) -> list[dict[str, float]]:
    """Quantile bins of predicted probability: mean predicted vs observed rate."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return [{"bin": int(b), "n": int((idx == b).sum()), "p_mean": float(p[idx == b].mean()),
             "obs_rate": float(y[idx == b].mean())} for b in range(len(edges) - 1) if (idx == b).any()]
