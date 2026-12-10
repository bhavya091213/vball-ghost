"""Pinhole camera from a floor homography (image px -> court floor metres).

Model: zero skew, square pixels, principal point at the image centre, so
``K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]``. The world frame is the contract court
frame with ``Z`` up (``X`` along the court, ``Y`` away from the camera, so
``Z = X x Y`` points up). A floor point ``(X, Y, 0)`` maps to the image through
``G = inv(H) = s K [r1 r2 t]``. With ``g1, g2`` the first two columns of
``K0 G`` (``K0`` shifts the principal point to the origin) the two rotation
constraints ``r1 . r2 = 0`` and ``|r1| = |r2|`` are linear in ``w = 1/f^2``:

    (g1x g2x + g1y g2y) w + g1z g2z = 0
    (g1x^2 + g1y^2 - g2x^2 - g2y^2) w + (g1z^2 - g2z^2) = 0

Real court homographies satisfy them only approximately, so the focal minimises their
normalised violation (see :func:`focal_from_homography`); when ``g1z, g2z`` vanish
(fronto-parallel view) the focal is unobservable and NaN is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_FOCAL = 200.0
MAX_FOCAL = 20000.0
MIN_TILT = 0.02  # below this the view is (near) fronto-parallel: focal unobservable


@dataclass(frozen=True)
class Camera:
    K: np.ndarray  # 3x3
    R: np.ndarray  # 3x3 world -> camera rotation
    t: np.ndarray  # 3 translation (camera frame)

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.column_stack([self.R, self.t])

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def focal(self) -> float:
        return float(self.K[0, 0])


def intrinsics(f: float, cx: float, cy: float) -> np.ndarray:
    if not (np.isfinite(f) and f > 0):
        raise ValueError(f"focal must be finite and positive, got {f}")
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


def _centred_inverse(H: np.ndarray, cx: float, cy: float) -> np.ndarray:
    Hm = np.asarray(H, dtype=np.float64)
    if Hm.shape != (3, 3) or not np.isfinite(Hm).all():
        raise ValueError("H must be a finite 3x3 matrix")
    G = np.linalg.inv(Hm)
    K0 = np.array([[1.0, 0, -cx], [0, 1.0, -cy], [0, 0, 1.0]])
    G0 = K0 @ G
    return G0 / np.linalg.norm(G0[:, :2])


def consistency(H: np.ndarray, f: float, cx: float, cy: float) -> float:
    """Pinhole inconsistency of ``H`` at focal ``f``: RMS of the normalised violations
    of ``r1 . r2 = 0`` (cosine) and ``|r1| = |r2|`` (relative). 0 = exact camera."""
    return float(np.sqrt(_violations(_centred_inverse(H, cx, cy), np.array([f]))[0]))


def _violations(G: np.ndarray, fs: np.ndarray) -> np.ndarray:
    g1, g2 = G[:, 0], G[:, 1]
    inv = 1.0 / fs[:, None]
    r1 = np.c_[g1[0] * inv, g1[1] * inv, np.full_like(inv, g1[2])]
    r2 = np.c_[g2[0] * inv, g2[1] * inv, np.full_like(inv, g2[2])]
    n1, n2 = np.linalg.norm(r1, axis=1), np.linalg.norm(r2, axis=1)
    cos = np.sum(r1 * r2, axis=1) / (n1 * n2)
    rel = (n1 - n2) / (n1 + n2)
    return 0.5 * (cos ** 2 + rel ** 2)


def focal_from_homography(H: np.ndarray, cx: float, cy: float) -> float:
    """Focal (px) best satisfying the two rotation constraints, minimising their
    normalised (geometric) violation over a log grid + local refinement. Real court
    homographies are not exact pinhole cameras, so the closed-form algebraic solution
    is unstable (one equation can give f^2 < 0); this never is. NaN for a
    near-fronto-parallel view or a minimum on the grid boundary."""
    G = _centred_inverse(H, cx, cy)
    fs = np.exp(np.linspace(np.log(MIN_FOCAL), np.log(MAX_FOCAL), 300))
    j = int(np.argmin(_violations(G, fs)))
    if j in (0, len(fs) - 1):
        return float("nan")
    fine = np.exp(np.linspace(np.log(fs[j - 1]), np.log(fs[j + 1]), 81))
    f = float(fine[int(np.argmin(_violations(G, fine)))])
    # perspective strength ~ sin(angle between floor normal and optical axis)
    tilt = f * np.hypot(G[2, 0], G[2, 1]) / np.linalg.norm(G[:2, :2])
    return f if tilt >= MIN_TILT else float("nan")


def _nearest_rotation(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1.0, 1.0, -1.0]) @ Vt
    return R


def camera_from_homography(H: np.ndarray, f: float, cx: float, cy: float) -> Camera:
    """Full camera ``K[R|t]`` for a given focal. Raises ValueError if the result puts
    the camera below the floor or the court behind the camera."""
    K = intrinsics(f, cx, cy)
    G = np.linalg.inv(np.asarray(H, dtype=np.float64))
    A = np.linalg.inv(K) @ G
    lam = 0.5 * (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    if lam < 1e-12:
        raise ValueError("degenerate homography (zero columns)")
    A = A / lam
    if A[2, 2] < 0:  # court centre region must be in front of the camera
        A = -A
    r1, r2, t = A[:, 0], A[:, 1], A[:, 2]
    R = _nearest_rotation(np.column_stack([r1, r2, np.cross(r1, r2)]))
    cam = Camera(K=K, R=R, t=t.copy())
    if cam.center[2] <= 0:
        raise ValueError(f"camera below the floor (Z={cam.center[2]:.2f})")
    return cam


def project(P: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Project world points ``[..., 3]`` with a 3x4 ``P``; behind-camera -> NaN."""
    p = np.asarray(xyz, dtype=np.float64)
    hom = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], axis=-1) @ np.asarray(P).T
    z = hom[..., 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = hom[..., :2] / z
    return np.where(z > 1e-9, uv, np.nan)


def ray(cam: Camera, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World ray (origin, unit direction) through pixel ``uv``."""
    d_cam = np.linalg.inv(cam.K) @ np.array([uv[0], uv[1], 1.0])
    d = cam.R.T @ d_cam
    return cam.center, d / np.linalg.norm(d)


def backproject_to_height(cam: Camera, uv: np.ndarray, z: float) -> np.ndarray:
    """World point where the ray through ``uv`` meets the plane ``Z = z`` (NaN if none)."""
    o, d = ray(cam, uv)
    if abs(d[2]) < 1e-9:
        return np.full(3, np.nan)
    s = (z - o[2]) / d[2]
    return o + s * d if s > 0 else np.full(3, np.nan)


def robust_focals(focals: np.ndarray, ok: np.ndarray, window: int = 9) -> np.ndarray:
    """Per-frame focal smoothed by a running median over valid frames (zoom changes
    slowly). Frames without a valid neighbour get the clip median; all-NaN -> NaN."""
    f = np.asarray(focals, dtype=np.float64)
    valid = np.asarray(ok, dtype=bool) & np.isfinite(f)
    out = np.full(f.shape, np.nan)
    if not valid.any():
        return out
    clip_med = float(np.median(f[valid]))
    half = window // 2
    for i in range(len(f)):
        lo, hi = max(0, i - half), min(len(f), i + half + 1)
        vals = f[lo:hi][valid[lo:hi]]
        out[i] = float(np.median(vals)) if len(vals) >= 3 else clip_med
    return out


def clip_cameras(H: np.ndarray, ok: np.ndarray, img_w: float, img_h: float
                 ) -> tuple[list[Camera | None], np.ndarray]:
    """Cameras for every frame of a clip ([41,3,3] homographies) using smoothed focals.
    Returns (cameras with None where unavailable, raw per-frame focals)."""
    cx, cy = img_w / 2.0, img_h / 2.0
    n = len(H)
    raw = np.full(n, np.nan)
    for i in range(n):
        if ok[i] and np.isfinite(H[i]).all():
            try:
                raw[i] = focal_from_homography(H[i], cx, cy)
            except (ValueError, np.linalg.LinAlgError):
                raw[i] = np.nan
    smooth = robust_focals(raw, ok)
    cams: list[Camera | None] = []
    for i in range(n):
        cam = None
        if ok[i] and np.isfinite(H[i]).all() and np.isfinite(smooth[i]):
            try:
                cam = camera_from_homography(H[i], smooth[i], cx, cy)
            except (ValueError, np.linalg.LinAlgError):
                cam = None
        cams.append(cam)
    return cams, raw
