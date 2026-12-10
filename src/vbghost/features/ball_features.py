"""Ball features around the contact frame ``c`` (image px normalised by image width).

- ``ball_c_x, ball_c_y``: ball pixel at ``c`` (gaps <= 2 frames linearly filled).
- ``set_vx, set_vy``: least-squares velocity over frames ``c-5 .. c`` (px/frame) / img_w.
- ``post_vx, post_vy``: least-squares velocity over ``c .. c+3`` / img_w (3 frames, not
  5: a blocked or quickly dug ball changes direction within a few frames).
- ``set_dw``: signed lateral travel along canonical ``w`` (metres) of the ball's floor
  proxy between ``c-10`` and ``c``. Floor proxy at frame ``i``: the ball pixel dropped
  vertically to the feet y of the horizontally nearest player and projected through
  ``H[i]`` (a ball high in the air cannot be projected directly); only attacking-side
  players are candidates (the set happens there). Frames are clamped to
  the tracked range 10..29. Noisy by construction; treat it as a coarse cue.
"""

from __future__ import annotations

import numpy as np

from vbghost.config import TRACK_FIRST_INDEX, TRACK_LAST_INDEX
from vbghost.events.contact import interpolate_gaps
from vbghost.features.positions import feet_px, slope, to_canonical
from vbghost.geometry.court import apply_h


def floor_proxy_px(pt: np.ndarray, boxes_i: np.ndarray) -> np.ndarray:
    """Ball pixel dropped to the feet y of the horizontally nearest box ([2], NaN if none)."""
    ok = np.isfinite(boxes_i).all(axis=1)
    if not ok.any() or not np.isfinite(pt).all():
        return np.full(2, np.nan)
    feet = feet_px(boxes_i[ok][:, None, :])[:, 0]
    k = int(np.argmin(np.abs(feet[:, 0] - pt[0])))
    return np.array([pt[0], max(pt[1], feet[k, 1])])


def _floor_w(ball: np.ndarray, boxes: np.ndarray, Hf: np.ndarray, i: int,
             attack_from: str) -> float:  # boxes: candidate rows only
    i = int(np.clip(i, TRACK_FIRST_INDEX, TRACK_LAST_INDEX))
    if not np.isfinite(Hf[i]).all():
        return float("nan")
    px = floor_proxy_px(ball[i], boxes[:, i])
    if not np.isfinite(px).all():
        return float("nan")
    return float(to_canonical(apply_h(Hf[i], px), attack_from)[1])


def ball_features(ball: np.ndarray, c: int, img_w: float, boxes: np.ndarray,
                  Hf: np.ndarray, attack_from: str,
                  proxy_rows: tuple[int, ...] | None = None) -> dict:
    """``proxy_rows``: track rows usable for the floor proxy (default: all)."""
    b = interpolate_gaps(np.asarray(ball, dtype=np.float64), 2)
    if proxy_rows:
        boxes = np.asarray(boxes)[list(proxy_rows)]
    scale = float(img_w) if img_w and np.isfinite(img_w) else float("nan")
    v_set = slope(b, c - 5, c) / scale
    v_post = slope(b, c, c + 3) / scale
    w_now = _floor_w(b, boxes, Hf, c, attack_from)
    w_before = _floor_w(b, boxes, Hf, c - 10, attack_from)
    return {
        "ball_c_x": float(b[c, 0]), "ball_c_y": float(b[c, 1]),
        "set_vx": float(v_set[0]), "set_vy": float(v_set[1]),
        "post_vx": float(v_post[0]), "post_vy": float(v_post[1]),
        "set_dw": w_now - w_before,
    }
