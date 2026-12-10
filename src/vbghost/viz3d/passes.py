""""What the model sees" passes for the edit: (a) pose skeletons of all players over the
darkened frame, (b) the detected court model projected onto the frame, (c) a top-down
tactical view with tracks."""
from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from vbghost.geometry.court import COURT_LENGTH, COURT_WIDTH, NET_X, apply_h
from vbghost.viz.video_scene import DIGGERS, TRACK_T0, TRACK_T1, _pose
from vbghost.viz3d import style as st
from vbghost.viz3d.billboards import COCO_BONES
from vbghost.viz3d.floor import court_segments
from vbghost.viz3d.scene import Scene3D

OUT = (1920, 1080)
REPEAT = 3  # output frames per source frame (25 fps source -> ~0.4x at 30 fps)
SH = 4
WHITE = (235, 235, 235)


def _ip(p) -> tuple[int, int]:
    return int(round(p[0] * (1 << SH))), int(round(p[1] * (1 << SH)))


def _frame(S: Scene3D, t: int, gain: float) -> tuple[np.ndarray, float] | None:
    img = S.clip.images[t]
    if img is None:
        return None
    k = OUT[0] / img.shape[1]
    big = cv2.resize(img, OUT, interpolation=cv2.INTER_LINEAR)
    return (big.astype(np.float32) * gain).astype(np.uint8), k


def _caption(img: np.ndarray, title: str, sub: str) -> np.ndarray:
    img = img.copy()
    img[:96] = (img[:96].astype(np.float32) * 0.25).astype(np.uint8)  # band behind the caption
    return st.text_items(img, [(title, (40, 34), 26, st.TEXT), (sub, (40, 72), 17, st.TEXT_DIM)])


def _role_of(S: Scene3D) -> dict[int, str]:
    return {p.tid: p.role for p in S.players if p.role}


def pose_pass(S: Scene3D) -> Iterator[np.ndarray]:
    pose = _pose(S.clip.vid, S.clip.clip)
    roles = _role_of(S)
    for t in range(len(S.clip.images)):
        fr = _frame(S, t, 0.3)
        if fr is None:
            continue
        base, k = fr
        glow = np.zeros_like(base)
        if pose is not None:
            for kp, tid in zip(pose[0], pose[1]):
                col = st.ROLES.get(roles.get(int(tid)), WHITE)
                p = kp[t]
                for a, b in COCO_BONES:
                    if p[a, 2] >= 0.3 and p[b, 2] >= 0.3 and np.isfinite(p[[a, b], :2]).all():
                        cv2.line(glow, _ip(p[a, :2] * k), _ip(p[b, :2] * k), col, 2, cv2.LINE_AA, SH)
                for j in range(17):
                    if p[j, 2] >= 0.3 and np.isfinite(p[j, :2]).all():
                        cv2.circle(glow, _ip(p[j, :2] * k), 3 << SH, col, -1, cv2.LINE_AA, SH)
        out = _caption(st.bloom(base, glow), "WHAT THE MODEL SEES / POSE",
                       f"match {S.clip.vid} clip {S.clip.clip} / COCO-17 keypoints per tracked player")
        yield from [out] * REPEAT


def _poly_img(Hinv: np.ndarray, a: np.ndarray, b: np.ndarray, k: float, n: int = 24) -> np.ndarray:
    pts = np.linspace(a[:2], b[:2], n)
    return apply_h(Hinv, pts) * k


def court_pass(S: Scene3D) -> Iterator[np.ndarray]:
    for t in range(len(S.clip.images)):
        fr = _frame(S, t, 0.5)
        if fr is None or not np.isfinite(S.clip.Hinv[t]).all():
            continue
        base, k = fr
        glow = np.zeros_like(base)
        for a, b, kind in court_segments():
            if kind == "grid":
                continue
            uv = _poly_img(S.clip.Hinv[t], a, b, k)
            col = (255, 230, 120) if kind == "line" else (200, 170, 90)
            cv2.polylines(glow, [np.round(uv * (1 << SH)).astype(np.int32)], False, col, 2,
                          cv2.LINE_AA, SH)
        for x in (0.0, NET_X, COURT_LENGTH):  # landmark corners
            for y in (0.0, COURT_WIDTH):
                uv = apply_h(S.clip.Hinv[t], np.array([[x, y]]))[0] * k
                cv2.circle(glow, _ip(uv), 6 << SH, (120, 255, 255), 2, cv2.LINE_AA, SH)
        cam = S.bcast.at(float(t), OUT)
        top = np.array([[NET_X, -0.5, 2.43], [NET_X, 9.5, 2.43]])
        uv = cam.project(top)
        if np.isfinite(uv).all():
            cv2.line(glow, _ip(uv[0]), _ip(uv[1]), (255, 255, 255), 2, cv2.LINE_AA, SH)
        out = _caption(st.bloom(base, glow), "WHAT THE MODEL SEES / COURT MODEL",
                       "per-frame floor homography (smoothed) + recovered camera: lines, corners, net tape")
        yield from [out] * REPEAT


PXM = 72.0  # tactical px per metre
ORIGIN = np.array([(OUT[0] - COURT_LENGTH * PXM) / 2, (OUT[1] - COURT_WIDTH * PXM) / 2 + 40])


def _tac(xy: np.ndarray) -> np.ndarray:
    """World (X, Y) -> tactical px; Y=0 (camera sideline) at the bottom."""
    xy = np.asarray(xy, float)
    return np.c_[ORIGIN[0] + xy[..., 0] * PXM, ORIGIN[1] + (COURT_WIDTH - xy[..., 1]) * PXM]


def tactical_pass(S: Scene3D) -> Iterator[np.ndarray]:
    t0, t1 = TRACK_T0, S.info.t1
    for t in range(t0, t1 + 1):
        base = st.background(OUT).copy()
        glow = np.zeros_like(base)
        for a, b, kind in court_segments():
            p, q = _tac(np.array([a[:2], b[:2]]))
            col = st.LINE_DIM if kind == "grid" else st.LINE
            cv2.line(base if kind == "grid" else glow, _ip(p), _ip(q), col, 1 if kind == "grid" else 2,
                     cv2.LINE_AA, SH)
        for p in S.players:
            tr = p.floor[t0:min(t, TRACK_T1) + 1]
            tr = tr[np.isfinite(tr).all(axis=1)]
            if not len(tr):
                continue
            col = st.ROLES[p.role] if p.role else (
                st.TEAM_DEF if (tr[-1, 0] - NET_X) * S.info.sgn > 0 else st.TEAM_ATT)
            uv = _tac(tr)
            cv2.polylines(glow, [np.round(uv * (1 << SH)).astype(np.int32)], False, st.dim(col, 0.6), 2,
                          cv2.LINE_AA, SH)
            cv2.circle(glow, _ip(uv[-1]), 9 << SH, col, -1, cv2.LINE_AA, SH)
            if p.role and S.ghost_on[DIGGERS.index(p.role)]:
                g = S.clip.ghost[DIGGERS.index(p.role)][min(t, TRACK_T1)]
                if np.isfinite(g).all():
                    cv2.circle(glow, _ip(_tac(g)[0]), 11 << SH, col, 2, cv2.LINE_AA, SH)
        # attack path only: the pre-contact set arc is reconstructed from too few points and
        # can project far off court (e.g. 9:42845), which reads as a stray spike top-down
        bt = S.ball[S.clip.c: t + 1, :2]
        bt = bt[np.isfinite(bt).all(axis=1)]
        if len(bt) > 1:
            cv2.polylines(glow, [np.round(_tac(bt) * (1 << SH)).astype(np.int32)], False, st.BALL, 2,
                          cv2.LINE_AA, SH)
        if S.land is not None and S.clip.arr_idx is not None and t >= S.clip.arr_idx:
            cv2.drawMarker(glow, tuple(int(v) for v in _tac(S.land)[0]), st.LAND, cv2.MARKER_TILTED_CROSS, 22, 2)
        out = _caption(st.bloom(base, glow), "WHAT THE MODEL SEES / TACTICAL",
                       "floor tracks from boxes + homography; filled = real, ring = hindsight ghost; ball floor path")
        out = st.text_items(out, [(f"t {(t - S.clip.c) / 25.0:+.2f} s", (OUT[0] - 260, 34), 24, st.TEXT)])
        yield from [out] * (REPEAT + 1)
