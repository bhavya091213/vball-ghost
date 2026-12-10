"""Billboards: vertical planes through a floor point that turn to face a camera around the
vertical axis; cutout textures, keypoint lifting and perspective-warped compositing."""
from __future__ import annotations

import cv2
import numpy as np

from vbghost.geometry.camera import Camera

Z_UP = np.array([0.0, 0.0, 1.0])
COCO_BONES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
              (11, 13), (13, 15), (12, 14), (14, 16))


def plane_basis(p0: np.ndarray, eye: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(normal n, right r) of the vertical plane through ``p0`` facing ``eye``: ``n`` is the
    horizontal unit direction p0 -> eye, ``r = Z x n`` points to the viewer's right."""
    d = np.asarray(eye, float) - np.asarray(p0, float)
    d[2] = 0.0
    nd = np.linalg.norm(d)
    n = d / nd if nd > 1e-9 else np.array([0.0, -1.0, 0.0])
    return n, np.cross(Z_UP, n)


def lift_points(cam: Camera, uv: np.ndarray, p0: np.ndarray, n: np.ndarray, r: np.ndarray
                ) -> np.ndarray:
    """Image points [N,2] -> billboard-local (a, z) [N,2] metres on the plane (p0, n)."""
    Kinv_R = cam.R.T @ np.linalg.inv(cam.K)
    uvh = np.c_[np.asarray(uv, float), np.ones(len(uv))]
    d = uvh @ Kinv_R.T  # world ray directions
    denom = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        s = ((p0 - cam.center) @ n) / denom
    q = cam.center + s[:, None] * d
    ok = np.isfinite(s) & (s > 0)
    loc = np.c_[(q - p0) @ r, q[:, 2]]
    return np.where(ok[:, None], loc, np.nan)


def corners_world(p0: np.ndarray, quad: np.ndarray, eye: np.ndarray) -> np.ndarray:
    """World corners [4,3] (TL, TR, BR, BL) of a billboard at floor point ``p0`` (X, Y)
    with local extent ``quad`` = (a_left, a_right, height), facing ``eye``."""
    P = np.array([p0[0], p0[1], 0.0])
    _, r = plane_basis(P, eye)
    al, ar, h = quad
    return np.array([P + al * r + h * Z_UP, P + ar * r + h * Z_UP, P + ar * r, P + al * r])


def local_to_world(p0: np.ndarray, loc: np.ndarray, eye: np.ndarray) -> np.ndarray:
    """Billboard-local (a, z) [N,2] -> world [N,3] for a billboard facing ``eye``."""
    P = np.array([p0[0], p0[1], 0.0])
    _, r = plane_basis(P, eye)
    return P + loc[:, :1] * r + loc[:, 1:2] * Z_UP


def cutout(img: np.ndarray, box: np.ndarray, mask: np.ndarray | None) -> np.ndarray | None:
    """RGBA crop of ``box`` with a feathered alpha from the box-relative ``mask`` (or a soft
    ellipse when segmentation failed)."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    if x2 - x1 < 4 or y2 - y1 < 8:
        return None
    crop = img[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    if mask is not None:
        a = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        a = np.clip((a - 0.35) / 0.3, 0, 1)
    else:
        a = np.zeros((h, w), np.float32)
        cv2.ellipse(a, (w // 2, h // 2), (int(w * 0.38), int(h * 0.48)), 0, 0, 360, 1.0, -1)
    a = cv2.GaussianBlur(a, (0, 0), max(0.6, 0.012 * h))
    return np.dstack([crop, (a * 255).astype(np.uint8)])


def warp_rgba(canvas: np.ndarray, rgba: np.ndarray, dst: np.ndarray, opacity: float = 1.0,
              tint: tuple | None = None, tint_mix: float = 0.0) -> np.ndarray | None:
    """Alpha-composite ``rgba`` warped to the image quad ``dst`` [4,2] (TL, TR, BR, BL) into
    ``canvas`` in place (canvas is a private render buffer). Returns the warped alpha
    [h,w] float plus its ROI origin via the tuple (alpha, x0, y0), or None if off-screen."""
    if not np.isfinite(dst).all():
        return None
    Hc, Wc = canvas.shape[:2]
    x0, y0 = np.floor(dst.min(axis=0)).astype(int)
    x1, y1 = np.ceil(dst.max(axis=0)).astype(int) + 1
    if x1 - x0 > 4 * Wc or y1 - y0 > 4 * Hc:
        return None
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, Wc), min(y1, Hc)
    if cx0 >= cx1 or cy0 >= cy1:
        return None
    h, w = rgba.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, (dst - [cx0, cy0]).astype(np.float32))
    out = cv2.warpPerspective(rgba, M, (cx1 - cx0, cy1 - cy0), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = out[..., 3:4].astype(np.float32) / 255.0 * opacity
    col = out[..., :3].astype(np.float32)
    if tint is not None:
        col = col * (1 - tint_mix) + np.array(tint, np.float32) * tint_mix
    roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    canvas[cy0:cy1, cx0:cx1] = (roi * (1 - a) + col * a).astype(np.uint8)
    return a[..., 0], cx0, cy0


def alpha_edge(alpha: np.ndarray) -> np.ndarray:
    """Thin outline band of a soft alpha (for glow edges)."""
    m = (alpha > 0.3).astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)
