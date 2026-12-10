"""Per-clip 3-D scene: smoothed broadcast camera, floor texture, all players as billboards
(feet point, plane-metric size, cutout texture, lifted skeleton), ghost diggers and ball."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vbghost.geometry.camera import Camera, clip_cameras
from vbghost.geometry.court import apply_h
from vbghost.io.tracks import load_tracks
from vbghost.viz.video_geom import smooth_track
from vbghost.viz.video_scene import DIGGERS, TRACK_T0, TRACK_T1, ClipScene, _pose
from vbghost.viz.video_seg import segment_box, stabilise
from vbghost.viz3d.billboards import cutout, lift_points, plane_basis
from vbghost.viz3d.camera_path import BroadcastTrack, SceneInfo, gauss_smooth
from vbghost.viz3d.floor import build_floor_texture

log = logging.getLogger(__name__)
GOOD_ARC = ("good", "approx")
G = 9.81
BALL_Z = 0.11  # ball centre height when resting on the floor
GHOST_MIN_M = 0.05  # ghosts closer than this to the real digger are not drawn


@dataclass(frozen=True)
class Player:
    tid: int
    role: str | None  # "L" / "M" / "R" for the diggers
    floor: np.ndarray  # [T,2] feet (X, Y), NaN outside tracked frames
    quad: np.ndarray  # [T,3] (a_left, a_right, height) m in the billboard plane
    tex: tuple  # per frame: RGBA uint8 cutout or None
    skel: np.ndarray | None  # [T,17,3] (a, z, conf) billboard-local metres


@dataclass(frozen=True)
class Scene3D:
    clip: ClipScene
    bcast: BroadcastTrack
    floor_tex: np.ndarray
    floor_alpha: np.ndarray
    players: tuple[Player, ...]
    ball: np.ndarray  # [T,3] world, NaN where unknown
    ball_mode: str  # "fit" / "landing" (arc to the observed landing) / "plane" (image track)
    land: np.ndarray | None  # (X, Y) observed floor landing
    gap_text: str | None  # "gap X m -> Y m with a R m earlier shift"
    ghost_on: tuple[bool, bool, bool]  # per digger L/M/R: ghost differs from actual
    info: SceneInfo


def _quad_and_skel(cams: list[Camera | None], box: np.ndarray, floor: np.ndarray,
                   kp: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    T = len(box)
    quad = np.full((T, 3), np.nan)
    skel = np.full((T, 17, 3), np.nan) if kp is not None else None
    for t in range(T):
        cam = cams[t]
        if cam is None or not (np.isfinite(box[t]).all() and np.isfinite(floor[t]).all()):
            continue
        p0 = np.array([floor[t, 0], floor[t, 1], 0.0])
        n, r = plane_basis(p0, cam.center)
        x1, y1, x2, y2 = box[t]
        loc = lift_points(cam, np.array([[x1, y2], [x2, y2], [(x1 + x2) / 2, y1]]), p0, n, r)
        if np.isfinite(loc).all():
            quad[t] = [loc[0, 0], loc[1, 0], loc[2, 1]]
        if skel is not None and np.isfinite(kp[t, :, :2]).all():
            skel[t, :, :2] = lift_points(cam, kp[t, :, :2], p0, n, r)
            skel[t, :, 2] = kp[t, :, 2]
    ok = np.isfinite(quad).all(axis=1) & (quad[:, 2] > 0.8) & (quad[:, 2] < 4.0) & \
        (quad[:, 1] - quad[:, 0] > 0.2) & (quad[:, 1] - quad[:, 0] < 3.0)
    if ok.sum() == 0:
        return np.full((T, 3), np.nan), skel
    sm = gauss_smooth(quad, ok, 1.2)
    has = np.isfinite(floor).all(axis=1)
    return np.where(has[:, None], sm, np.nan), skel


def _players(sc: ClipScene, sample: pd.Series, cams: list) -> tuple[Player, ...]:
    tr = load_tracks(sc.vid, sc.clip)
    pose = _pose(sc.vid, sc.clip)
    roles = {}
    for j, k in enumerate(DIGGERS):
        tid = sample.get(f"dig{k}_tid")
        if pd.notna(tid):
            roles[int(tid)] = (k, j)
    out = []
    T = len(sc.images)
    for i, tid in enumerate(tr.track_ids):
        box = tr.boxes[i]
        feet = np.stack([(box[:, 0] + box[:, 2]) / 2, box[:, 3]], -1)
        raw = np.array([apply_h(sc.H[t], feet[t]) if np.isfinite(feet[t]).all() else [np.nan] * 2
                        for t in range(T)])
        floor = smooth_track(raw, sigma=1.0)
        kp = None
        if pose is not None:
            ph = np.flatnonzero(pose[1] == tid)
            kp = pose[0][ph[0]] if len(ph) else None
        role = roles.get(int(tid))
        if role is not None:
            masks = list(sc.masks[role[1]])
        else:
            masks = stabilise([segment_box(sc.images[t], box[t], None if kp is None else kp[t])
                               if sc.images[t] is not None else None
                               for t in range(TRACK_T0, TRACK_T1 + 1)])
        tex = [None] * T
        for t in range(TRACK_T0, TRACK_T1 + 1):
            m = masks[t - TRACK_T0]
            if sc.images[t] is not None and np.isfinite(box[t]).all():
                tex[t] = cutout(sc.images[t], box[t], m)
        quad, skel = _quad_and_skel(cams, box, floor, kp)
        out.append(Player(int(tid), role[0] if role else None, floor, quad, tuple(tex), skel))
    return tuple(out)


def _ray_plane(cam: Camera, uv: np.ndarray, p0: np.ndarray, n: np.ndarray) -> np.ndarray:
    d = cam.R.T @ np.linalg.inv(cam.K) @ np.array([uv[0], uv[1], 1.0])
    denom = float(d @ n)
    if abs(denom) < 1e-9:
        return np.full(3, np.nan)
    s = float((p0 - cam.center) @ n) / denom
    return cam.center + s * d if s > 0 else np.full(3, np.nan)


def ballistic_through(p0: np.ndarray, p1: np.ndarray, T: float, ts: np.ndarray) -> np.ndarray:
    """Drag-free ballistic positions [len(ts),3] of the arc leaving ``p0`` at t=0 and
    reaching ``p1`` at t=T (s): v0 = (p1 - p0 - g T^2 / 2) / T."""
    if not T > 0:
        raise ValueError(f"flight time must be positive, got {T}")
    g = np.array([0.0, 0.0, -G])
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v0 = (p1 - p0 - 0.5 * g * T * T) / T
    ts = np.asarray(ts, float)[:, None]
    return p0 + v0 * ts + 0.5 * g * ts * ts


def _landing_arc(sc: ClipScene, pts: np.ndarray, arc_row, sample: pd.Series, fit: bool,
                 fps: float) -> np.ndarray | None:
    """Post-contact arc constrained to end on the observed floor landing (None if unknown)."""
    if sc.arrival is None or sc.arr_idx is None:
        return None
    if not bool(sample.get("arr_floor", True)):
        return None
    T_f = float(sc.arr_idx - sc.c)
    if T_f < 2:
        return None
    if fit:
        p0 = np.array([arc_row["contact_X"], arc_row["contact_Y"], arc_row["contact_Z"]], float)
    elif np.isfinite(pts[sc.c]).all():
        p0 = pts[sc.c]
    else:
        a = sc.attacker if sc.attacker is not None else np.array([9.0, 4.5])
        p0 = np.array([a[0], a[1], 3.0])
    ks = np.arange(sc.c, len(pts))
    arc = ballistic_through(p0, np.array([*sc.arrival, BALL_Z]), T_f / fps, (ks - sc.c) / fps)
    arc[ks > sc.arr_idx] = [*sc.arrival, BALL_Z]  # rests at the landing point
    return arc


def fill_gaps(pts: np.ndarray, max_gap: int = 8) -> np.ndarray:
    """Linearly interpolate interior NaN runs of [T, D] up to ``max_gap`` rows long."""
    out = np.array(pts, float)
    fin = np.flatnonzero(np.isfinite(out).all(axis=1))
    for a, b in zip(fin[:-1], fin[1:]):
        if 1 < b - a <= max_gap + 1:
            w = (np.arange(a + 1, b) - a)[:, None] / (b - a)
            out[a + 1:b] = (1 - w) * out[a] + w * out[b]
    return out


def _ball(sc: ClipScene, cams: list, arc_row: pd.Series | None, sample: pd.Series
          ) -> tuple[np.ndarray, str]:
    T = len(sc.images)
    att = sc.attacker if sc.attacker is not None else np.array([9.0, 4.5])
    pts = np.full((T, 3), np.nan)
    fit = arc_row is not None and str(arc_row.get("quality")) in GOOD_ARC and \
        all(pd.notna(arc_row.get(k)) for k in ("contact_X", "contact_Y", "contact_Z"))
    fps = float(arc_row["fps"]) if arc_row is not None and pd.notna(arc_row.get("fps")) else 25.0
    post_n = None
    if sc.arrival is not None and np.linalg.norm(sc.arrival - att) > 0.5:
        d = (sc.arrival - att) / np.linalg.norm(sc.arrival - att)
        post_n = np.array([-d[1], d[0], 0.0])
    for t in range(T):
        uv, cam = sc.ball[t], cams[t]
        if cam is None or not (np.isfinite(uv).all() and uv.max() > 0):
            continue
        if t <= sc.c or post_n is None:
            p = _ray_plane(cam, uv, np.array([att[0], att[1], 0.0]), np.array([1.0, 0.0, 0.0]))
        else:
            p = _ray_plane(cam, uv, np.array([att[0], att[1], 0.0]), post_n)
        if np.isfinite(p).all() and 0.0 <= p[2] <= 9.0 and -6 <= p[0] <= 24 and -5 <= p[1] <= 14:
            pts[t] = p
    pts = fill_gaps(pts)
    pre = np.isfinite(pts).all(axis=1) & (np.arange(T) <= sc.c)
    if pre.sum() >= 3:
        pts = np.where(pre[:, None], gauss_smooth(pts, pre, 0.8), pts)
    arc = _landing_arc(sc, pts, arc_row, sample, fit, fps)
    if arc is not None:  # contact -> observed landing, replaces the post-contact image track
        out = pts.copy()
        out[sc.c:] = arc
        if fit:  # blend the image-track approach into the fitted contact point
            for k in range(max(0, sc.c - 3), sc.c):
                if np.isfinite(out[k]).all():
                    w = (k - (sc.c - 4)) / 4.0
                    out[k] = (1 - w) * out[k] + w * arc[0]
        return out, ("fit" if fit else "landing")
    ok = np.isfinite(pts).all(axis=1)
    if ok.sum() >= 3:
        pts = np.where(ok[:, None], gauss_smooth(pts, ok, 0.8), np.nan)
    return pts, "plane"


def _ghost_on(row: pd.Series, r: str) -> tuple[bool, bool, bool]:
    out = []
    for k in DIGGERS:
        a = np.array([row.get(f"dig{k}_d"), row.get(f"dig{k}_w")], float)
        g = np.array([row.get(f"dig{k}_d_ghost_{r}"), row.get(f"dig{k}_w_ghost_{r}")], float)
        out.append(bool(np.isfinite(a).all() and np.isfinite(g).all()
                        and np.linalg.norm(g - a) > GHOST_MIN_M))
    return tuple(out)


def _gap_text(row: pd.Series, r: str) -> str | None:
    a, b = row.get("gap_actual"), row.get(f"gap_after_{r}")
    if pd.isna(a) or pd.isna(b):
        return None
    return f"gap {float(a):.1f} m → {float(b):.1f} m with a {float(r):g} m earlier shift"


def build_scene3d(sc: ClipScene, sample: pd.Series, arc_row: pd.Series | None,
                  ghost_row: pd.Series, radius: str) -> Scene3D:
    h, w = sc.images[sc.frames[0]].shape[:2]
    ok = np.zeros(len(sc.images), bool)
    ok[list(sc.frames)] = True
    cams, _ = clip_cameras(sc.H, ok, float(w), float(h))
    bcast = BroadcastTrack.from_cameras(cams, (w, h))
    tex, alpha = build_floor_texture(list(sc.images), sc.H, list(sc.frames),
                                     load_tracks(sc.vid, sc.clip).boxes)
    players = _players(sc, sample, cams)
    ball, mode = _ball(sc, cams, arc_row, sample)
    t1 = TRACK_T1
    if sc.arr_idx is not None:
        t1 = int(np.clip(sc.arr_idx + 3, TRACK_T1, min(TRACK_T1 + 8, len(sc.images) - 1)))
    info = SceneInfo(t0=TRACK_T0, t1=t1, c=sc.c, sgn=1.0 if sc.attack_from == "left" else -1.0,
                     attacker=sc.attacker if sc.attacker is not None else np.array([9.0, 4.5]),
                     broadcast=bcast)
    log.info("vid %d clip %d: %d players, ball %s (%d pts), floor coverage %.0f%%", sc.vid, sc.clip,
             len(players), mode, int(np.isfinite(ball).all(axis=1).sum()), 100 * (alpha > 0.5).mean())
    return Scene3D(sc, bcast, tex, alpha, players, ball, mode, sc.arrival, _gap_text(ghost_row, radius),
                   _ghost_on(ghost_row, radius), info)
