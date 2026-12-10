"""Virtual pinhole camera maths (pure numpy): look-at, projection, near-plane clipping,
floor homography and horizon mask. World frame = contract court frame (X along the court,
Y away from the broadcast camera, Z up); camera frame = OpenCV (x right, y down, z forward)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEAR = 0.3  # m, near clipping plane


@dataclass(frozen=True)
class VCam:
    eye: np.ndarray  # [3] world position
    R: np.ndarray  # [3,3] world -> camera rotation (rows: right, down, forward)
    f: float  # focal in px
    size: tuple[int, int]  # (W, H) output pixels

    @property
    def K(self) -> np.ndarray:
        W, H = self.size
        return np.array([[self.f, 0.0, W / 2.0], [0.0, self.f, H / 2.0], [0.0, 0.0, 1.0]])

    @property
    def t(self) -> np.ndarray:
        return -self.R @ self.eye

    @property
    def forward(self) -> np.ndarray:
        return self.R[2]

    def to_cam(self, xyz: np.ndarray) -> np.ndarray:
        """World points [..., 3] -> camera coordinates [..., 3]."""
        return (np.asarray(xyz, float) - self.eye) @ self.R.T

    def depth(self, xyz: np.ndarray) -> np.ndarray:
        return self.to_cam(xyz)[..., 2]

    def project(self, xyz: np.ndarray) -> np.ndarray:
        """World points [..., 3] -> pixels [..., 2]; points behind the near plane -> NaN."""
        pc = self.to_cam(xyz)
        z = pc[..., 2:3]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = pc[..., :2] / z * self.f + np.array(self.size, float) / 2.0
        return np.where(z > NEAR, uv, np.nan)

    def floor_homography(self) -> np.ndarray:
        """3x3 mapping floor (X, Y, 1) -> image pixels (homogeneous)."""
        return self.K @ np.column_stack([self.R[:, 0], self.R[:, 1], self.t])

    def horizon_mask(self) -> np.ndarray:
        """bool [H, W]: pixels whose viewing ray hits the floor in front of the camera."""
        W, H = self.size
        n = (self.R.T @ np.linalg.inv(self.K))[2]  # world-Z of the ray direction, linear in (u, v)
        u = np.arange(W, dtype=np.float32)[None, :]
        v = np.arange(H, dtype=np.float32)[:, None]
        rz = n[0] * u + n[1] * v + n[2]
        return rz * np.sign(-self.eye[2] if self.eye[2] != 0 else -1.0) > 1e-6

    def scaled(self, size: tuple[int, int]) -> "VCam":
        """Same view at another output size (focal scaled with the width)."""
        return VCam(self.eye, self.R, self.f * size[0] / self.size[0], size)


def look_at_rotation(eye: np.ndarray, target: np.ndarray,
                     up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """World->camera rotation looking from ``eye`` at ``target`` with image-up ``up``.
    Raises ValueError if the view direction is (anti)parallel to ``up``."""
    fwd = np.asarray(target, float) - np.asarray(eye, float)
    nf = np.linalg.norm(fwd)
    if nf < 1e-9:
        raise ValueError("eye and target coincide")
    fwd = fwd / nf
    right = np.cross(fwd, np.asarray(up, float))
    nr = np.linalg.norm(right)
    if nr < 1e-6:
        raise ValueError("view direction parallel to the up vector")
    right = right / nr
    down = np.cross(fwd, right)
    return np.vstack([right, down, fwd])


def look_at(eye, target, f: float, size: tuple[int, int], up=(0.0, 0.0, 1.0)) -> VCam:
    e = np.asarray(eye, float)
    return VCam(e, look_at_rotation(e, np.asarray(target, float), np.asarray(up, float)), float(f), size)


def clip_segment(cam: VCam, a: np.ndarray, b: np.ndarray, near: float = NEAR
                 ) -> tuple[np.ndarray, np.ndarray] | None:
    """Clip the world segment a-b to the half-space in front of the near plane."""
    za, zb = cam.depth(a), cam.depth(b)
    if za < near and zb < near:
        return None
    a2, b2 = np.asarray(a, float), np.asarray(b, float)
    if za < near:
        a2 = a2 + (b2 - a2) * (near + 1e-6 - za) / (zb - za)
    elif zb < near:
        b2 = b2 + (a2 - b2) * (near + 1e-6 - zb) / (za - zb)
    return a2, b2


def rotation_log(R: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix (angle in [0, pi])."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return np.zeros(3)
    if np.pi - ang < 1e-6:  # 180 deg: axis from the symmetric part
        M = (R + np.eye(3)) / 2.0
        ax = M[int(np.argmax(np.diag(M)))]
        return ax / np.linalg.norm(ax) * ang
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / (2.0 * np.sin(ang)) * ang


def rotation_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues: axis-angle vector -> rotation matrix."""
    ang = float(np.linalg.norm(w))
    if ang < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) / ang
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx


def orthonormalize(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    out = U @ Vt
    if np.linalg.det(out) < 0:
        out = U @ np.diag([1.0, 1.0, -1.0]) @ Vt
    return out


def blend_cams(a: VCam, b: VCam, s: float) -> VCam:
    """Interpolate two cameras: eye linear, rotation geodesic, focal log-linear."""
    s = float(np.clip(s, 0.0, 1.0))
    eye = (1 - s) * a.eye + s * b.eye
    R = rotation_exp(s * rotation_log(b.R @ a.R.T)) @ a.R
    f = float(np.exp((1 - s) * np.log(a.f) + s * np.log(b.f)))
    return VCam(eye, R, f, a.size)
