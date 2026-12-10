"""One replay frame: sample the scene at fractional time ``tau``, paint it from a virtual
camera, add the HUD."""
from __future__ import annotations

import numpy as np

from vbghost.geometry.court import NET_X
from vbghost.viz.video import DISCLAIMER
from vbghost.viz.video_scene import DIGGERS, TRACK_T0, TRACK_T1
from vbghost.viz3d import render as rd
from vbghost.viz3d import style as st
from vbghost.viz3d.camera_path import SRC_FPS, Shot
from vbghost.viz3d.scene import Scene3D
from vbghost.viz3d.vcam import VCam

TRAIL = 10  # ball trail samples (half-frame spacing)
BALL_NOTE = {"fit": "ball: 3-D fit, landing fixed to the observed floor point",
             "landing": "ball: arc from contact to the observed landing (depth approx.)",
             "plane": "ball: image track on a vertical plane (depth approx.)"}


def sample(arr: np.ndarray, tau: float, lo: int = 0, hi: int | None = None) -> np.ndarray:
    """Linear interpolation of ``arr`` [T, ...] at fractional index ``tau`` clamped to
    [lo, hi]; NaN neighbours fall back to the nearest finite row within the range."""
    hi = len(arr) - 1 if hi is None else hi
    tau = float(np.clip(tau, lo, hi))
    fin = np.isfinite(arr.reshape(len(arr), -1)).all(axis=1)
    fin[:lo] = False
    fin[hi + 1:] = False
    if not fin.any():
        return np.full(arr.shape[1:], np.nan)
    i0, i1 = int(np.floor(tau)), int(np.ceil(tau))
    if fin[i0] and fin[i1]:
        s = tau - i0
        return (1 - s) * arr[i0] + s * arr[i1]
    idx = np.flatnonzero(fin)
    return arr[idx[np.argmin(np.abs(idx - tau))]]


def _tex(p, tau: float):
    t = int(np.clip(round(tau), TRACK_T0, TRACK_T1))
    for dt in (0, -1, 1, -2, 2, -3, 3):
        k = t + dt
        if TRACK_T0 <= k <= TRACK_T1 and p.tex[k] is not None:
            return p.tex[k]
    return None


def _items(S: Scene3D, cam: VCam, tau: float, ghost_a: float, skeletons: bool):
    """Paintable items as (depth, side_X, draw_fn)."""
    items = []
    for p in S.players:
        xy = sample(p.floor, tau, TRACK_T0, TRACK_T1)
        quad = sample(p.quad, tau, TRACK_T0, TRACK_T1)
        tex = _tex(p, tau)
        if not (np.isfinite(xy).all() and np.isfinite(quad).all()) or tex is None:
            continue
        P = np.array([xy[0], xy[1], 0.0])
        col = st.ROLES.get(p.role) if p.role else None
        sk = sample(p.skel, tau, TRACK_T0, TRACK_T1) if (skeletons and p.role and p.skel is not None) else None

        def draw(L, xy=xy, quad=quad, tex=tex, col=col, sk=sk):
            rd.billboard(L, cam, xy, quad, tex, edge=col)
            if sk is not None and col is not None:
                rd.skeleton(L, cam, xy, sk, col)
        items.append((cam.depth(P), xy[0] - NET_X, draw))
        if p.role is not None and ghost_a > 0 and S.ghost_on[DIGGERS.index(p.role)]:
            j = DIGGERS.index(p.role)
            g = sample(S.clip.ghost[j], tau, TRACK_T0, TRACK_T1)
            if np.isfinite(g).all():
                items.append((cam.depth(np.array([g[0], g[1], 0.0])), g[0] - NET_X,
                              lambda L, g=g, quad=quad, tex=tex, col=col:
                              rd.ghost(L, cam, g, quad, tex, col, ghost_a)))
    b = sample(S.ball, tau)
    if np.isfinite(b).all() and _ball_visible(S, tau):
        trail = np.array([sample(S.ball, tau - 0.5 * k) if tau - 0.5 * k >= 0 and
                          _ball_visible(S, tau - 0.5 * k) else np.full(3, np.nan)
                          for k in range(TRAIL, -1, -1)])
        items.append((cam.depth(b), b[0] - NET_X, lambda L: rd.ball(L, cam, b, trail)))
    return items


def _ball_visible(S: Scene3D, tau: float) -> bool:
    fin = np.flatnonzero(np.isfinite(S.ball).all(axis=1))
    return len(fin) > 0 and fin[0] <= tau <= fin[-1]


def _floor_marks(L, S: Scene3D, cam: VCam, tau: float, ghost_a: float) -> None:
    for p in S.players:
        xy = sample(p.floor, tau, TRACK_T0, TRACK_T1)
        if p.role is None and np.isfinite(xy).all():
            side = st.TEAM_DEF if (xy[0] - NET_X) * S.info.sgn > 0 else st.TEAM_ATT
            rd.ring(L, cam, xy, side, 0.3, 1)
    for p in S.players:
        if p.role is None:
            continue
        col = st.ROLES[p.role]
        xy = sample(p.floor, tau, TRACK_T0, TRACK_T1)
        if not np.isfinite(xy).all():
            continue
        rd.ring(L, cam, xy, col, 0.45, 2)
        g = sample(S.clip.ghost[DIGGERS.index(p.role)], tau, TRACK_T0, TRACK_T1)
        if ghost_a > 0 and S.ghost_on[DIGGERS.index(p.role)] and np.isfinite(g).all():
            rd.ring(L, cam, g, st.dim(col, ghost_a), 0.45, 2, fill=0.22 * ghost_a)
            rd.arrow(L, cam, xy, g, st.dim(col, ghost_a))
    b = sample(S.ball, tau)
    if np.isfinite(b).all() and _ball_visible(S, tau):
        rd.ball_shadow(L, cam, b)
    if S.land is not None:
        arr = S.clip.arr_idx if S.clip.arr_idx is not None else S.info.t1
        a = float(np.clip((tau - S.clip.c) / max(1.0, arr - S.clip.c), 0, 1))
        lines = ("observed landing",) + ((S.gap_text,) if S.gap_text else ())
        rd.landing_marker(L, cam, S.land, a, lines)


def _labels(L, S: Scene3D, cam: VCam, tau: float, ghost_a: float) -> None:
    for p in S.players:
        if p.role is None:
            continue
        col = st.ROLES[p.role]
        xy = sample(p.floor, tau, TRACK_T0, TRACK_T1)
        quad = sample(p.quad, tau, TRACK_T0, TRACK_T1)
        if not (np.isfinite(xy).all() and np.isfinite(quad).all()):
            continue
        uv = cam.project(np.array([xy[0], xy[1], quad[2] + 0.25]))
        if np.isfinite(uv).all():
            L.labels.append((f"dig{p.role}", (int(uv[0]) - 20, int(uv[1]) - 22), 17, col))
        g = sample(S.clip.ghost[DIGGERS.index(p.role)], tau, TRACK_T0, TRACK_T1)
        j = DIGGERS.index(p.role)
        shift = S.clip.ghost[j][S.clip.c] - S.clip.actual[j][S.clip.c]
        if ghost_a > 0.3 and S.ghost_on[j] and np.isfinite(g).all() and np.linalg.norm(g - xy) > 0.4:
            ug = cam.project(np.array([g[0], g[1], quad[2] + 0.25]))
            if np.isfinite(ug).all() and np.isfinite(shift).all():
                L.labels.append((f"ghost +{np.linalg.norm(shift):.1f}m", (int(ug[0]) - 45, int(ug[1]) - 40),
                                 15, st.dim(col, ghost_a)))


def _hud(L, S: Scene3D, shot: Shot, tau: float, size) -> None:
    W, H = size
    k = W / 1920.0
    sc = S.clip
    dt = (tau - sc.c) / SRC_FPS
    L.labels += [
        (f"MATCH {sc.vid} / CLIP {sc.clip}", (int(40 * k), int(34 * k)), int(26 * k), st.TEXT),
        (f"attack zone {sc.zone} from the {sc.attack_from} / ball not dug / hindsight ghost, R = {sc.radius} m",
         (int(40 * k), int(70 * k)), int(17 * k), st.TEXT_DIM),
        (shot.caption, (int(40 * k), int(96 * k)), int(17 * k), st.TEXT_DIM),
        (f"t {dt:+.2f} s {'CONTACT' if abs(tau - sc.c) < 0.5 else ''}", (int(W - 300 * k), int(34 * k)),
         int(24 * k), st.TEXT),
        (BALL_NOTE[S.ball_mode],
         (int(W - 720 * k), int(68 * k)), int(16 * k), st.TEXT_DIM),
        (DISCLAIMER, (int(40 * k), int(H - 44 * k)), int(16 * k), st.TEXT_DIM),
    ]
    x = int(W - 520 * k)
    for i, r in enumerate(DIGGERS):
        L.labels.append((f"■ dig{r}", (x + int(i * 110 * k), int(H - 70 * k)), int(18 * k), st.ROLES[r]))
    L.labels.append(("solid = real · translucent = ghost", (x, int(H - 44 * k)), int(16 * k), st.TEXT_DIM))


def render_frame(S: Scene3D, shot: Shot, i: int, size=None, hud: bool = True,
                 skeletons: bool = True) -> np.ndarray:
    cam = shot.cams[i] if size is None else shot.cams[i].scaled(size)
    tau, ga = float(shot.taus[i]), float(shot.ghost_alpha[i])
    L = rd.Layers(cam.size)
    rd.draw_floor(L, cam, S.floor_tex, S.floor_alpha)
    rd.draw_court(L, cam)
    _floor_marks(L, S, cam, tau, ga)
    items = _items(S, cam, tau, ga, skeletons)
    cam_side = cam.eye[0] - NET_X
    order = rd.painter_order(np.array([d for d, _, _ in items]), np.array([s for _, s, _ in items]),
                             0.0 if abs(cam_side) < 0.5 else cam_side)
    for j in order:
        if j < 0:
            rd.draw_net(L, cam)
        else:
            items[j][2](L)
    _labels(L, S, cam, tau, ga)
    if hud:
        _hud(L, S, shot, tau, cam.size)
    return rd.finish(L)
