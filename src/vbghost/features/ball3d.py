"""3D ballistic fit of a spiked ball from its 2D track and per-frame cameras.

State at contact: position ``p0`` and velocity ``v0`` (world metres, Z up). Motion:
gravity plus optional quadratic air drag ``a = g - k |v| v`` with a FIXED physical
coefficient (volleyball: m=0.27 kg, d=0.21 m, Cd~0.45 -> k~0.035 1/m), never fitted.
Observations are ball pixels at frames ``c + j`` (time ``j / fps``) seen through that
frame's camera. The fit minimises a robust (soft-L1) reprojection error plus weak priors
on the contact point (attacker floor position, height ~3.0 m), with box bounds on the
contact height (2-3.8 m), its distance to the net and the speed range (5-35 m/s).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from vbghost.geometry.camera import Camera, backproject_to_height, project
from vbghost.geometry.court import NET_X, check_side

G = 9.81
DRAG_K = 0.035
DIG_Z = 0.4
SUBSTEPS = 4
CONTACT_Z = (2.0, 3.8)
CONTACT_Z_PRIOR = (3.0, 0.4)  # mean, sd (m)
ATT_PRIOR_SD = 1.0  # m, contact horizontal vs attacker take-off feet
SPEED = (5.0, 35.0)
PIX_SCALE = 2.0  # px, soft-L1 transition
MAX_T = 3.0  # s, horizon for landing search


@dataclass(frozen=True)
class FitResult:
    p0: np.ndarray
    v0: np.ndarray
    rmse_px: float
    n_obs: int
    cond: float
    cov: np.ndarray  # 6x6 (p0, v0), NaN if singular
    land0: np.ndarray  # (X, Y) at Z=0
    land_dig: np.ndarray  # (X, Y) at Z=DIG_Z (descending)
    tof0: float  # s, contact -> Z=0
    tof_dig: float
    sigma_land: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))  # X, Y sd


def simulate(p0: np.ndarray, v0: np.ndarray, times: np.ndarray, k: float = DRAG_K,
             exact: bool = False) -> np.ndarray:
    """Positions [len(times), 3] at non-decreasing times >= 0 (s).

    Default: closed form with drag acting along the launch direction at the launch
    rate (speed ``|v0| / (1 + k|v0|t)``) and the gravity-induced velocity damped at the
    same rate; exact when k = 0, within a few cm over a spike's flight (see tests). ``exact=True`` integrates ``a = g - k|v|v``
    with RK4 (slow, reference only)."""
    ts = np.asarray(times, dtype=np.float64)
    if ts.ndim != 1 or (len(ts) and (ts[0] < 0 or np.any(np.diff(ts) < 0))):
        raise ValueError("times must be a non-decreasing 1D array starting at >= 0")
    p0, v0 = np.asarray(p0, float), np.asarray(v0, float)
    g = np.array([0.0, 0.0, -G])
    if not exact:
        sp = float(np.linalg.norm(v0))
        kv = k * sp
        if kv > 1e-9:
            s_ = np.log1p(kv * ts) / kv
            # gravity-induced velocity damped at the launch drag rate k|v(t)|
            q = ts ** 2 / 4 + 0.5 * (ts / kv - np.log1p(kv * ts) / kv ** 2)
        else:
            s_, q = ts, 0.5 * ts ** 2
        return p0 + np.outer(s_, v0) + np.outer(q, g)
    out = np.empty((len(ts), 3))
    x, v, t = p0, v0, 0.0
    for n, target in enumerate(ts):
        span = target - t
        if span > 0:
            m = max(1, int(np.ceil(span * 30 * SUBSTEPS)))
            for _ in range(m):
                x, v = _rk4(x, v, span / m, k)
            t = target
        out[n] = x
    return out


def _acc(v: np.ndarray, k: float) -> np.ndarray:
    return np.array([0.0, 0.0, -G]) - k * np.linalg.norm(v) * v


def _rk4(x, v, h, k):
    a1 = _acc(v, k)
    a2 = _acc(v + 0.5 * h * a1, k)
    a3 = _acc(v + 0.5 * h * a2, k)
    a4 = _acc(v + h * a3, k)
    x_new = x + h * (v + h / 6.0 * (a1 + a2 + a3))
    v_new = v + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
    return x_new, v_new


def crossing(p0: np.ndarray, v0: np.ndarray, z: float, k: float = DRAG_K,
             dt: float = 0.002) -> tuple[np.ndarray, float]:
    """First descending crossing of height ``z``: ((X, Y), time s); NaN if none."""
    ts = np.arange(0.0, MAX_T + dt, dt)
    pos = simulate(p0, v0, ts, k)
    hit = np.nonzero((pos[:-1, 2] > z) & (pos[1:, 2] <= z))[0]
    if len(hit) == 0:
        return np.full(2, np.nan), float("nan")
    i = hit[0]
    a = (pos[i, 2] - z) / (pos[i, 2] - pos[i + 1, 2])
    return pos[i, :2] + a * (pos[i + 1, :2] - pos[i, :2]), float(ts[i] + a * dt)


def _residuals(theta, P, uv, ts, k, prior_xy, net_dir):
    p0, v0 = theta[:3], theta[3:]
    pos = simulate(p0, v0, ts, k)
    hom = np.einsum("nij,nj->ni", P, np.c_[pos, np.ones(len(pos))])
    z = np.where(hom[:, 2] > 1e-6, hom[:, 2], 1e-6)
    r = ((hom[:, :2] / z[:, None]) - uv).ravel()
    pri = [(p0[2] - CONTACT_Z_PRIOR[0]) / CONTACT_Z_PRIOR[1] * PIX_SCALE]
    if prior_xy is not None:
        pri += list((p0[:2] - prior_xy) / ATT_PRIOR_SD * PIX_SCALE)
    speed = float(np.linalg.norm(v0))
    pen = max(0.0, SPEED[0] - speed) + max(0.0, speed - SPEED[1])
    toward = float(v0[0] * net_dir)  # a spike must travel towards the defence
    pen += max(0.0, -toward)
    return np.concatenate([r, np.array(pri), [10.0 * pen]])


def _bounds(side: str) -> tuple[np.ndarray, np.ndarray]:
    if check_side(side) == "left":
        xlo, xhi = NET_X - 6.0, NET_X + 0.5
    else:
        xlo, xhi = NET_X - 0.5, NET_X + 6.0
    lo = np.array([xlo, -2.0, CONTACT_Z[0], -SPEED[1], -SPEED[1], -SPEED[1]])
    hi = np.array([xhi, 11.0, CONTACT_Z[1], SPEED[1], SPEED[1], SPEED[1]])
    return lo, hi


def _inits(cam0: Camera, uv0: np.ndarray, cam1: Camera, uv1: np.ndarray, dt1: float,
           lo: np.ndarray, hi: np.ndarray) -> list[np.ndarray]:
    out = []
    for z0 in (2.7, 3.1, 3.5):
        p0 = backproject_to_height(cam0, uv0, z0)
        if not np.isfinite(p0).all():
            continue
        for z1 in (0.5, 1.5, 2.5):
            p1 = backproject_to_height(cam1, uv1, z1)
            if not np.isfinite(p1).all():
                continue
            v0 = (p1 - p0) / dt1
            v0[2] += 0.5 * G * dt1
            out.append(np.clip(np.r_[p0, v0], lo + 1e-6, hi - 1e-6))
    return out


def fit_ballistic(cams: list[Camera], uv: np.ndarray, frames: np.ndarray, fps: float,
                  side: str, prior_xy: np.ndarray | None = None,
                  k: float = DRAG_K) -> FitResult:
    """Fit contact state to ball pixels ``uv`` [n,2] seen at frame offsets ``frames``
    (>= 0, relative to contact) by ``cams``. ``side`` = attack_from (attackers' side)."""
    uv = np.asarray(uv, dtype=np.float64)
    fr = np.asarray(frames, dtype=np.float64)
    if len(cams) != len(uv) or len(uv) != len(fr):
        raise ValueError("cams, uv and frames must have equal length")
    if len(uv) < 3:
        raise ValueError(f"need >= 3 observations, got {len(uv)}")
    if not np.isfinite(uv).all():
        raise ValueError("uv must be finite")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if fr[0] < 0 or np.any(np.diff(fr) <= 0):
        raise ValueError("frames must be increasing offsets >= 0 from contact")
    ts = fr / fps  # t = 0 at contact; observations may start after it
    P = np.stack([c.P for c in cams])
    lo, hi = _bounds(side)
    net_dir = 1.0 if side == "left" else -1.0
    pxy = None if prior_xy is None or not np.isfinite(prior_xy).all() else np.asarray(prior_xy)
    best = None
    for th0 in _inits(cams[0], uv[0], cams[-1], uv[-1], ts[-1], lo, hi):
        sol = least_squares(_residuals, th0, bounds=(lo, hi), loss="soft_l1",
                            f_scale=PIX_SCALE, args=(P, uv, ts, k, pxy, net_dir))
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise ValueError("no valid initialisation (rays miss the contact heights)")
    return _summarise(best, P, uv, ts, k)


def _summarise(sol, P, uv, ts, k) -> FitResult:
    p0, v0 = sol.x[:3], sol.x[3:]
    pos = simulate(p0, v0, ts, k)
    proj = np.stack([project(P[i], pos[i]) for i in range(len(ts))])
    rmse = float(np.sqrt(np.nanmean(np.sum((proj - uv) ** 2, axis=1))))
    J = sol.jac[: 2 * len(ts) + 3]
    s = np.linalg.svd(J, compute_uv=False)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    dof = max(1, 2 * len(ts) - 6)
    sig2 = max(float(np.sum((proj - uv) ** 2)) / dof, 1.0)  # px^2, floor 1 px
    try:
        cov = np.linalg.inv(J.T @ J) * sig2
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.nan)
    land0, tof0 = crossing(p0, v0, 0.0, k)
    land_dig, tof_dig = crossing(p0, v0, DIG_Z, k)
    sigma = _propagate(cov, p0, v0, k)
    return FitResult(p0=p0, v0=v0, rmse_px=rmse, n_obs=len(ts), cond=cond, cov=cov,
                     land0=land0, land_dig=land_dig, tof0=tof0, tof_dig=tof_dig,
                     sigma_land=sigma)


def _propagate(cov: np.ndarray, p0, v0, k, n: int = 60, seed: int = 0) -> np.ndarray:
    """SD of the dig-height landing (X, Y) by sampling the Gaussian state covariance."""
    if not np.isfinite(cov).all():
        return np.full(2, np.nan)
    rng = np.random.default_rng(seed)
    try:
        draws = rng.multivariate_normal(np.r_[p0, v0], cov, size=n, method="eigh")
    except (np.linalg.LinAlgError, ValueError):
        return np.full(2, np.nan)
    pts = np.array([crossing(d[:3], d[3:], DIG_Z, k, dt=0.005)[0] for d in draws])
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < n // 2:
        return np.full(2, np.inf)
    q = np.percentile(pts, [16, 84], axis=0)
    return (q[1] - q[0]) / 2.0


FPS_RANGE = (15.0, 45.0)


def _set_residuals(theta, P, uv, frames, k, prior_end):
    p, v, fps = theta[:3], theta[3:6], theta[6]
    ts = np.r_[frames, frames[-1] + 1.0] / fps
    pos = simulate(p, v, ts, k)
    hom = np.einsum("nij,nj->ni", P, np.c_[pos[:-1], np.ones(len(frames))])
    z = np.where(hom[:, 2] > 1e-6, hom[:, 2], 1e-6)
    r = ((hom[:, :2] / z[:, None]) - uv).ravel()
    end = pos[-1]  # ball one frame after the last observation ~ attack contact
    pri = [(end[2] - CONTACT_Z_PRIOR[0]) / CONTACT_Z_PRIOR[1] * PIX_SCALE]
    if prior_end is not None:
        pri += list((end[:2] - prior_end) / ATT_PRIOR_SD * PIX_SCALE)
    return np.concatenate([r, np.array(pri)])


def fit_set_fps(cams: list[Camera], uv: np.ndarray, frames: np.ndarray,
                prior_end: np.ndarray | None = None, k: float = DRAG_K
                ) -> tuple[float, float, float]:
    """Frame rate from a free-flight set arc (frames counted from its first
    observation, ending just before the attack contact). Gravity (and drag) are fixed
    in physical units, so the arc's curvature in frames fixes the time scale.
    Returns (fps, rmse_px, fps_sd)."""
    uv = np.asarray(uv, dtype=np.float64)
    fr = np.asarray(frames, dtype=np.float64) - float(frames[0])
    if len(uv) < 6 or len(cams) != len(uv) or not np.isfinite(uv).all():
        raise ValueError("need >= 6 finite observations with matching cameras")
    P = np.stack([c.P for c in cams])
    pe = None if prior_end is None or not np.isfinite(prior_end).all() else np.asarray(prior_end)
    lo = np.array([-5.0, -5.0, 0.5, -20, -20, -20, FPS_RANGE[0]])
    hi = np.array([23.0, 14.0, 12.0, 20, 20, 20, FPS_RANGE[1]])
    best = None
    for z0 in (3.0, 4.5, 6.0):
        p = backproject_to_height(cams[0], uv[0], z0)
        q = backproject_to_height(cams[-1], uv[-1], 3.0)
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            continue
        for fps0 in (25.0, 30.0):
            T = fr[-1] / fps0
            v = (q - p) / max(T, 1e-3)
            v[2] += 0.5 * G * T
            th0 = np.clip(np.r_[p, v, fps0], lo + 1e-6, hi - 1e-6)
            sol = least_squares(_set_residuals, th0, bounds=(lo, hi), loss="soft_l1",
                                f_scale=PIX_SCALE, args=(P, uv, fr, k, pe))
            if best is None or sol.cost < best.cost:
                best = sol
    if best is None:
        raise ValueError("no valid initialisation for the set arc")
    n = len(uv)
    r = best.fun[: 2 * n].reshape(n, 2)
    rmse = float(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(rmse ** 2, 1.0)
        sd = float(np.sqrt(cov[6, 6]))
    except np.linalg.LinAlgError:
        sd = float("nan")
    return float(best.x[6]), rmse, sd
