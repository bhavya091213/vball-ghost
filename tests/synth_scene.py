"""Synthetic spike clip with a known homography (shared by the feature tests)."""

from __future__ import annotations

import numpy as np

from vbghost.features.build import ClipInputs
from vbghost.geometry.court import apply_h, canonical_to_world
from vbghost.io.tracks import ClipTracks

# world -> image (sideline camera: far sideline higher and smaller in the image)
H_WI = np.array([[60.0, 10.0, 100.0], [0.0, -25.0, 600.0], [0.0, -0.02, 1.0]])
H_IW = np.linalg.inv(H_WI)
BOX_W, BOX_H = 40.0, 100.0
C = 20

# canonical positions (d, w); attackers have d < 0
ATTACKER = (-2.0, 4.0)
BLOCKERS = [(0.5, 3.5), (0.5, 4.8)]
DIGGERS = {"L": (5.5, 1.0), "M": (7.5, 4.5), "R": (5.0, 8.0)}
OFF = (3.0, 7.0)
ATT_TEAM = [(-7.0, 2.0), (-7.0, 6.0), (-4.0, 1.0), (-4.0, 7.5), (-1.0, 7.0)]


def to_px(dw, side: str) -> np.ndarray:
    return apply_h(H_WI, canonical_to_world(np.asarray(dw, float), side))


def box_from_feet(feet: np.ndarray, lift: float = 0.0) -> np.ndarray:
    u, v = feet
    return np.array([u - BOX_W / 2, v - lift - BOX_H, u + BOX_W / 2, v - lift])


def _track(dw_frames: list, side: str, lift: np.ndarray | None = None) -> np.ndarray:
    out = np.full((41, 4), np.nan)
    for i in range(10, 30):
        out[i] = box_from_feet(to_px(dw_frames[i], side), 0.0 if lift is None else lift[i])
    return out


def _jump(start: int, stop: int, height: float) -> np.ndarray:
    lift = np.zeros(41)
    lift[start:stop + 1] = height * np.sin(np.linspace(0, np.pi, stop - start + 3)[1:-1])
    return lift


def kp_standing(feet: np.ndarray, crouch: bool = False) -> np.ndarray:
    """Simple COCO-17 skeleton standing on ``feet`` (px), conf 0.9."""
    u, v = feet
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[0, :2] = (u, v - 95)
    k[1:5, :2] = (u, v - 97)
    k[5, :2], k[6, :2] = (u - 10, v - 80), (u + 10, v - 80)
    k[11, :2], k[12, :2] = (u - 8, v - 50), (u + 8, v - 50)
    knee_dy = 25
    k[13, :2], k[14, :2] = (u - 8 + (25 if crouch else 0), v - knee_dy), (u + 8 + (25 if crouch else 0), v - knee_dy)
    k[15, :2], k[16, :2] = (u - 8, v), (u + 8, v)
    k[7, :2], k[8, :2] = (u - 12, v - 65), (u + 12, v - 65)
    k[9, :2], k[10, :2] = (u - 12, v - 45), (u + 12, v - 45)
    return k


def make_clip(side: str = "left", ball_to: str = "floor", court_ok: bool = True,
              target: tuple[float, float] = (6.5, 2.5)) -> ClipInputs:
    """Scene in canonical coordinates mapped to world for ``side``; c = 20.

    ``ball_to``: 'floor' -> lands untouched at canonical ``target`` at index 27 and
    bounces; 'digM' -> flies into digger M's box at index 27 and is popped up.
    """
    tracks, ids, actions = [], [], []

    def add(dw_frames, label, lift=None):
        tracks.append(_track(dw_frames, side, lift))
        ids.append(len(ids))
        actions.append(label)

    # attacker approaches along -d (towards the net) then jumps at 18..24
    att = [(ATTACKER[0] - 0.15 * max(0, 17 - i), ATTACKER[1]) for i in range(41)]
    add(att, "spiking", _jump(18, 24, 40.0))
    for b in BLOCKERS:
        add([b] * 41, "blocking", _jump(18, 24, 30.0))
    for key in "LMR":
        add([DIGGERS[key]] * 41, "digging")
    add([OFF] * 41, "standing")
    for p in ATT_TEAM:
        add([p] * 41, "standing")

    boxes = np.stack(tracks)
    att_box = boxes[0, C]
    ball = np.full((41, 2), np.nan)
    contact_px = np.array([(att_box[0] + att_box[2]) / 2 + 5, att_box[1] - 20])
    target = to_px(DIGGERS["M"], side) - [0, 50] if ball_to == "digM" else to_px(target, side)
    for i in range(41):
        if i <= C:
            ball[i] = contact_px + np.array([2.0, 3.0]) * (i - C)  # rising set (y up)
        elif i <= 27:
            ball[i] = contact_px + (target - contact_px) * (i - C) / 7.0
        else:
            ball[i] = target + np.array([4.0, -6.0]) * (i - 27)
    n = len(ids)
    frame_actions = np.array([[a] * 41 for a in actions], dtype=object)
    present = np.isfinite(boxes).all(axis=2)
    tr = ClipTracks(1, 100, np.array(ids), boxes, tuple(actions), frame_actions,
                    np.zeros((n, 41), bool), np.zeros((n, 41), bool), np.zeros((n, 41), bool),
                    present)
    ok = np.full(41, court_ok)
    ok[5] = False
    court = {"H": np.repeat(H_IW[None], 41, axis=0), "ok": ok, "score": np.full(41, 0.9)}
    kpts = np.full((n, 41, 17, 3), np.nan)
    for t in range(n):
        for i in range(10, 30):
            b = boxes[t, i]
            kpts[t, i] = kp_standing(np.array([(b[0] + b[2]) / 2, b[3]]), crouch=t in (3, 4, 5))
    pose = {"kpts": kpts.astype(np.float32), "track_ids": np.array(ids)}
    return ClipInputs(1, 100, side, ball, tr, court, pose, 1280.0, 720.0, "unknown", 40.0)
