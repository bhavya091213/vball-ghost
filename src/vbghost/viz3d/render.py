"""Software renderer for the replay: floor warp, anti-aliased 3-D lines with glow, net,
painter-ordered billboards / ghosts / skeletons / ball, bloom."""
from __future__ import annotations

import cv2
import numpy as np

from vbghost.geometry.court import NET_HEIGHT_MEN, NET_X
from vbghost.viz3d import style as st
from vbghost.viz3d.billboards import COCO_BONES, alpha_edge, corners_world, local_to_world, warp_rgba
from vbghost.viz3d.floor import court_segments, floor_arrow, floor_circle, floor_ellipse, tex_to_world
from vbghost.viz3d.vcam import VCam, clip_segment

SHIFT = 4  # sub-pixel bits for cv2 drawing
_S = float(1 << SHIFT)
NET_DEPTH = 1.0  # m of mesh below the tape
POST_Y = (-1.0, 10.0)
BALL_R = 0.105


class Layers:
    """Private render buffers: ``base`` (alpha-composited) and ``glow`` (additive)."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.base = st.background(size).copy()
        self.glow = np.zeros_like(self.base)
        self.labels: list[tuple[str, tuple[int, int], int, tuple]] = []


def _ipts(uv: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(uv) * _S).astype(np.int32)


def draw_floor(L: Layers, cam: VCam, tex: np.ndarray, alpha: np.ndarray) -> None:
    W, H = cam.size
    M = cam.floor_homography() @ tex_to_world()
    col = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = cv2.warpPerspective(alpha, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = np.where(cam.horizon_mask(), a, 0.0)[..., None]
    L.base[:] = (L.base * (1 - a) + col * a).astype(np.uint8)


def line3d(L: Layers, cam: VCam, a, b, color, thick: int = 1, glow: tuple | None = None,
           glow_thick: int | None = None) -> None:
    seg = clip_segment(cam, np.asarray(a, float), np.asarray(b, float))
    if seg is None:
        return
    uv = cam.project(np.array(seg))
    if not np.isfinite(uv).all() or np.abs(uv).max() > 1e5:
        return
    p, q = _ipts(uv)
    cv2.line(L.base, tuple(p), tuple(q), color, thick, cv2.LINE_AA, SHIFT)
    if glow is not None:
        cv2.line(L.glow, tuple(p), tuple(q), glow, glow_thick or thick, cv2.LINE_AA, SHIFT)


def poly3d(L: Layers, cam: VCam, pts: np.ndarray, color, thick: int = 1, glow=None,
           base: bool = True) -> None:
    for a, b in zip(pts[:-1], pts[1:]):
        seg = clip_segment(cam, a, b)
        if seg is None:
            continue
        uv = cam.project(np.array(seg))
        if not np.isfinite(uv).all() or np.abs(uv).max() > 1e5:
            continue
        p, q = _ipts(uv)
        if base:
            cv2.line(L.base, tuple(p), tuple(q), color, thick, cv2.LINE_AA, SHIFT)
        if glow is not None:
            cv2.line(L.glow, tuple(p), tuple(q), glow, thick, cv2.LINE_AA, SHIFT)


def fill_floor_poly(L: Layers, cam: VCam, pts: np.ndarray, color, alpha: float) -> None:
    if (cam.depth(pts) < 0.5).any():
        return
    uv = cam.project(pts)
    if not np.isfinite(uv).all():
        return
    over = L.base.copy()
    cv2.fillPoly(over, [_ipts(uv)], color, cv2.LINE_AA, SHIFT)
    cv2.addWeighted(over, alpha, L.base, 1 - alpha, 0, dst=L.base)


def draw_court(L: Layers, cam: VCam) -> None:
    for a, b, kind in court_segments():
        if kind == "grid":
            line3d(L, cam, a, b, st.LINE_DIM, 1)
        elif kind == "line":
            line3d(L, cam, a, b, st.LINE, 2, glow=st.dim(st.LINE, 0.45), glow_thick=2)
        else:
            line3d(L, cam, a, b, st.dim(st.LINE, 0.8), 1, glow=st.dim(st.LINE, 0.3))


def draw_net(L: Layers, cam: VCam) -> None:
    top, bot = NET_HEIGHT_MEN, NET_HEIGHT_MEN - NET_DEPTH
    y0, y1 = -0.5, 9.5
    quad = np.array([[NET_X, y0, top], [NET_X, y1, top], [NET_X, y1, bot], [NET_X, y0, bot]])
    if (cam.depth(quad) > 0.5).all():
        uv = cam.project(quad)
        over = L.base.copy()
        cv2.fillPoly(over, [_ipts(uv)], st.NET, cv2.LINE_AA, SHIFT)
        cv2.addWeighted(over, 0.13, L.base, 0.87, 0, dst=L.base)
    mesh = st.dim(st.NET, 0.42)
    for y in np.arange(y0, y1 + 1e-6, 0.25):
        line3d(L, cam, (NET_X, y, bot), (NET_X, y, top), mesh, 1)
    for z in np.arange(bot, top, 0.25):
        line3d(L, cam, (NET_X, y0, z), (NET_X, y1, z), mesh, 1)
    line3d(L, cam, (NET_X, y0, top), (NET_X, y1, top), (245, 245, 245), 2, glow=(150, 150, 150))
    line3d(L, cam, (NET_X, y0, bot), (NET_X, y1, bot), st.dim(st.NET, 0.7), 1)
    for y in POST_Y:
        line3d(L, cam, (NET_X, y, 0.0), (NET_X, y, top + 0.15), st.NET, 3, glow=st.dim(st.NET, 0.4))
        line3d(L, cam, (NET_X, y, top), (NET_X, np.clip(y, y0, y1), top), st.NET, 1)


def painter_order(depths: np.ndarray, sides: np.ndarray, cam_side: float) -> list[int]:
    """Draw order for items around the net. Items on the far side of the net (relative to
    the camera) come first, then the net (``-1``), then near-side items; each group far ->
    near by depth. ``cam_side == 0`` (camera above the net) draws the net first."""
    d = np.asarray(depths, float)
    s = np.sign(np.asarray(sides, float))
    idx = np.argsort(-d, kind="stable")
    if cam_side == 0:
        return [-1] + [int(i) for i in idx]
    far = [int(i) for i in idx if s[i] != np.sign(cam_side)]
    near = [int(i) for i in idx if s[i] == np.sign(cam_side)]
    return far + [-1] + near


def billboard(L: Layers, cam: VCam, p0: np.ndarray, quad: np.ndarray, rgba: np.ndarray,
              edge: tuple | None = None) -> None:
    dst = cam.project(corners_world(p0, quad, cam.eye))
    res = warp_rgba(L.base, rgba, dst)
    if res is not None and edge is not None:
        a, x0, y0 = res
        e = alpha_edge(a)
        roi = L.glow[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
        roi[e] = np.maximum(roi[e], np.array(st.dim(edge, 0.7), np.uint8))


def ghost(L: Layers, cam: VCam, p0: np.ndarray, quad: np.ndarray, rgba: np.ndarray,
          color: tuple, alpha: float) -> None:
    if alpha <= 0.01:
        return
    sil = np.dstack([np.full(rgba.shape[:2] + (3,), color, np.uint8), rgba[..., 3]])
    dst = cam.project(corners_world(p0, quad, cam.eye))
    res = warp_rgba(L.base, sil, dst, opacity=0.55 * alpha)
    if res is None:
        return
    a, x0, y0 = res
    e = alpha_edge(a / max(alpha, 1e-3))
    roi = L.glow[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
    add = (a[..., None] * 0.35 * np.array(color, np.float32)).astype(np.uint8)
    np.maximum(roi, add, out=roi)
    roi[e] = np.maximum(roi[e], (np.array(color, np.float32) * alpha).astype(np.uint8))


def skeleton(L: Layers, cam: VCam, p0: np.ndarray, skel: np.ndarray, color: tuple,
             conf: float = 0.3) -> None:
    if not np.isfinite(skel[:, :2]).all():
        return
    w = local_to_world(p0, skel[:, :2], cam.eye)
    uv = cam.project(w)
    for a, b in COCO_BONES:
        if skel[a, 2] >= conf and skel[b, 2] >= conf and np.isfinite(uv[[a, b]]).all():
            p, q = _ipts(uv[[a, b]])
            cv2.line(L.glow, tuple(p), tuple(q), color, 2, cv2.LINE_AA, SHIFT)
    for k in range(5, 17):
        if skel[k, 2] >= conf and np.isfinite(uv[k]).all():
            cv2.circle(L.glow, tuple(_ipts(uv[k])), 3 << SHIFT, st.dim(color, 1.0), -1, cv2.LINE_AA, SHIFT)


def ring(L: Layers, cam: VCam, xy: np.ndarray, color, r: float = 0.45, thick: int = 2,
         fill: float = 0.0) -> None:
    pts = floor_circle(xy, r)
    if fill > 0:
        fill_floor_poly(L, cam, pts, color, fill)
    poly3d(L, cam, pts, color, thick, glow=st.dim(color, 0.8))


def arrow(L: Layers, cam: VCam, a: np.ndarray, b: np.ndarray, color) -> None:
    for pl in floor_arrow(a, b):
        poly3d(L, cam, pl, color, 2, glow=st.dim(color, 0.9))


def landing_marker(L: Layers, cam: VCam, xy: np.ndarray, alpha: float,
                   lines: tuple[str, ...]) -> None:
    """Observed floor landing: glowing ring + cross on the floor and labels below it."""
    if alpha <= 0.01:
        return
    r = 0.5
    pts = floor_ellipse(xy, r, r)
    fill_floor_poly(L, cam, pts, st.LAND, 0.2 * alpha)
    poly3d(L, cam, pts, st.dim(st.LAND, alpha), 2, glow=st.dim(st.LAND, 0.9 * alpha))
    for d in ((0.25, 0), (0, 0.25)):
        a = np.array([xy[0] - d[0], xy[1] - d[1], 0.0])
        b = np.array([xy[0] + d[0], xy[1] + d[1], 0.0])
        line3d(L, cam, a, b, st.dim(st.LAND, alpha), 2, glow=st.dim(st.LAND, alpha))
    uv = cam.project(np.array([xy[0], xy[1], 0.0]))
    uv_r = cam.project(np.array([xy[0] + r, xy[1], 0.0]))
    if np.isfinite(uv).all() and np.isfinite(uv_r).all():
        off = int(max(14, np.hypot(*(uv_r - uv)) + 8))
        for i, txt in enumerate(lines):
            L.labels.append((txt, (int(uv[0]) - 60, int(uv[1]) + off + 22 * i), 18 - 2 * min(i, 1),
                             st.dim(st.LAND, max(alpha, 0.3))))


def ball_shadow(L: Layers, cam: VCam, p: np.ndarray) -> None:
    r = 0.14 + 0.03 * p[2]
    pts = floor_ellipse(p[:2], r, r, 24)
    fill_floor_poly(L, cam, pts, (0, 0, 0), float(np.clip(0.55 - 0.05 * p[2], 0.2, 0.55)))


def ball(L: Layers, cam: VCam, p: np.ndarray, trail: np.ndarray) -> None:
    pts = [q for q in trail if np.isfinite(q).all()]
    for i in range(1, len(pts)):
        k = i / max(1, len(pts) - 1)
        poly3d(L, cam, np.array([pts[i - 1], pts[i]]), st.dim(st.BALL, 0.25 * k), 2,
               glow=st.dim(st.BALL, 0.7 * k), base=False)
    if not np.isfinite(p).all() or cam.depth(p) < 0.5:
        return
    uv = cam.project(p)
    r = max(4.0, cam.f * BALL_R / cam.depth(p))
    c = tuple(_ipts(uv))
    cv2.circle(L.glow, c, int(r * 2.2 * _S), st.dim(st.BALL, 0.35), -1, cv2.LINE_AA, SHIFT)
    cv2.circle(L.base, c, int(r * _S), st.BALL, -1, cv2.LINE_AA, SHIFT)
    cv2.circle(L.glow, c, int(r * 0.8 * _S), st.BALL_CORE, -1, cv2.LINE_AA, SHIFT)


def finish(L: Layers) -> np.ndarray:
    out = st.bloom(L.base, L.glow)
    out = st.vignette(out)
    return st.text_items(out, L.labels)
