"""Virtual camera paths ("shots"): eased moves, the smoothed recovered broadcast camera and
the scene-time schedule (slow motion, holds, freeze at contact)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vbghost.viz3d.vcam import VCam, blend_cams, look_at, orthonormalize

PATHS = ("broadcast_to_high", "overhead", "behind", "orbit_freeze")
OUT_FPS = 30
SRC_FPS = 25.0
SLOWMO = 0.3  # scene plays at 0.3x real time
PRE_HOLD, POST_HOLD = 30, 40  # output frames
FREEZE_FRAMES = 120  # 4 s orbit at contact
ORBIT_DEG = 120.0


def ease(x) -> np.ndarray:
    """Smootherstep on [0, 1] (clipped): zero velocity and acceleration at both ends."""
    u = np.clip(np.asarray(x, float), 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def gauss_smooth(x: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 over valid rows; invalid rows take the nearest
    valid smoothed value. ``x`` is [T, ...]. Returns a new array."""
    x = np.asarray(x, float)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        raise ValueError("no valid samples to smooth")
    T = len(x)
    out = np.empty_like(x)
    for t in range(T):
        w = np.exp(-0.5 * ((idx - t) / sigma) ** 2)
        if w.sum() < 1e-3:  # far from every valid sample
            w = (idx == idx[np.argmin(np.abs(idx - t))]).astype(float)
        out[t] = np.tensordot(w / w.sum(), x[idx], axes=1)
    return out


@dataclass(frozen=True)
class BroadcastTrack:
    """Per-frame recovered broadcast camera, temporally smoothed (eye, rotation, focal)."""
    eye: np.ndarray  # [T,3]
    R: np.ndarray  # [T,3,3]
    f: np.ndarray  # [T]
    size: tuple[int, int]  # broadcast image (W, H)

    @staticmethod
    def from_cameras(cams: list, size: tuple[int, int], sigma: float = 2.0) -> "BroadcastTrack":
        T = len(cams)
        valid = np.array([c is not None for c in cams])
        if not valid.any():
            raise ValueError("no recovered broadcast camera in the clip")
        eye, R, f = np.zeros((T, 3)), np.tile(np.eye(3), (T, 1, 1)), np.ones(T)
        for i, c in enumerate(cams):
            if c is not None:
                eye[i], R[i], f[i] = c.center, c.R, c.focal
        eye_s = gauss_smooth(eye, valid, sigma)
        R_s = np.array([orthonormalize(m) for m in gauss_smooth(R, valid, sigma)])
        f_s = np.exp(gauss_smooth(np.log(f), valid, sigma))
        return BroadcastTrack(eye_s, R_s, f_s, size)

    def at(self, tau: float, size: tuple[int, int]) -> VCam:
        """Camera at fractional frame ``tau``, rescaled to the output ``size``."""
        T = len(self.f)
        tau = float(np.clip(tau, 0, T - 1))
        i0 = int(np.floor(tau))
        i1, s = min(i0 + 1, T - 1), tau - i0
        a = VCam(self.eye[i0], self.R[i0], float(self.f[i0]), self.size)
        b = VCam(self.eye[i1], self.R[i1], float(self.f[i1]), self.size)
        return blend_cams(a, b, s).scaled(size)


@dataclass(frozen=True)
class SceneInfo:
    """What a path needs to know about the clip (world metres)."""
    t0: int  # first scene frame index
    t1: int  # last scene frame index
    c: int  # contact frame index
    sgn: float  # +1 if the defenders are on X > 9, else -1
    attacker: np.ndarray  # (X, Y) attacker take-off, or the net centre
    broadcast: BroadcastTrack


@dataclass(frozen=True)
class Shot:
    name: str
    taus: np.ndarray  # [N] scene time (fractional frame index) per output frame
    cams: tuple[VCam, ...]
    ghost_alpha: np.ndarray  # [N] 0..1
    caption: str


def play(t0: float, t1: float) -> np.ndarray:
    n = max(2, int(round((t1 - t0) * OUT_FPS / (SRC_FPS * SLOWMO))))
    return np.linspace(t0, t1, n)


def timeline(si: SceneInfo) -> np.ndarray:
    return np.concatenate([np.full(PRE_HOLD, float(si.t0)), play(si.t0, si.t1),
                           np.full(POST_HOLD, float(si.t1))])


def high_view(si: SceneInfo, size) -> VCam:
    s = si.sgn
    return look_at((9 - 4.0 * s, -11.0, 12.5), (9 + 2.0 * s, 4.5, 0.0), 0.68 * size[0], size)


def overhead_view(size) -> VCam:
    # ~65 deg elevation, not straight down: vertical billboards would collapse to slivers
    return look_at((9.0, -7.0, 24.5), (9.0, 4.2, 0.0), 0.95 * size[0], size)


def _behind_views(si: SceneInfo, size) -> tuple[VCam, VCam]:
    s, ax, ay = si.sgn, si.attacker[0], si.attacker[1]
    a = look_at((9 + 18.0 * s, 4.5, 7.5), (9.0, 4.5, 0.5), 0.55 * size[0], size)
    b = look_at((9 + 17.0 * s, 0.5 * (4.5 + ay), 3.4), (ax, ay, 1.6), 0.62 * size[0], size)
    return a, b


def orbit_cam(centre: np.ndarray, radius: float, height: float, az_deg: float, size,
              f: float) -> VCam:
    a = np.radians(az_deg)
    eye = centre + np.array([radius * np.cos(a), radius * np.sin(a), height])
    return look_at(eye, centre + np.array([0.0, 0.0, 0.6]), f, size)


def _move(n: int, start: int, length: int) -> np.ndarray:
    return ease((np.arange(n) - start) / max(1, length))


def make_shot(name: str, si: SceneInfo, size: tuple[int, int]) -> Shot:
    if name == "orbit_freeze":
        return _orbit_shot(si, size)
    taus = timeline(si)
    n = len(taus)
    if name == "broadcast_to_high":
        s = _move(n, PRE_HOLD, int(0.85 * (n - PRE_HOLD - POST_HOLD // 2)))
        hi = high_view(si, size)
        cams = [blend_cams(si.broadcast.at(t, size), hi, float(k)) for t, k in zip(taus, s)]
        cap = "recovered broadcast camera -> high three-quarter view"
    elif name == "overhead":
        s = _move(n, PRE_HOLD // 2, int(0.6 * n))
        a, b = high_view(si, size), overhead_view(size)
        cams = [blend_cams(a, b, float(k)) for k in s]
        cap = "high tactical view"
    elif name == "behind":
        s = _move(n, PRE_HOLD // 2, int(0.7 * n))
        a, b = _behind_views(si, size)
        cams = [blend_cams(a, b, float(k)) for k in s]
        cap = "behind the defence, looking at the attack"
    else:
        raise ValueError(f"unknown path {name!r}; choose from {PATHS}")
    return Shot(name, taus, tuple(cams), np.ones(n), cap)


def _orbit_shot(si: SceneInfo, size) -> Shot:
    pre = play(si.t0, si.c)
    post = play(si.c, si.t1)
    taus = np.concatenate([np.full(PRE_HOLD, float(si.t0)), pre, np.full(FREEZE_FRAMES, float(si.c)),
                           post, np.full(POST_HOLD, float(si.t1))])
    n = len(taus)
    f0 = PRE_HOLD + len(pre)  # first freeze frame
    centre = np.array([9 + 2.0 * si.sgn, 4.5, 0.0])
    az0 = -90.0 - 12.0 * si.sgn
    drift = 12.0 * si.sgn * ease((np.arange(n) - PRE_HOLD) / max(1, len(pre)))
    orbit = ORBIT_DEG * si.sgn * ease((np.arange(n) - f0) / FREEZE_FRAMES)
    az = az0 + drift + orbit
    radius = 15.0 - 2.5 * ease((np.arange(n) - f0) / FREEZE_FRAMES)
    height = 8.5 - 2.5 * ease((np.arange(n) - f0) / FREEZE_FRAMES)
    cams = tuple(orbit_cam(centre, r, h, a, size, 0.62 * size[0]) for a, r, h in zip(az, radius, height))
    ghost = ease((np.arange(n) - f0 - 10) / (FREEZE_FRAMES * 0.5))
    return Shot("orbit_freeze", taus, cams, ghost, "bullet time at contact: ghosts fade in")
