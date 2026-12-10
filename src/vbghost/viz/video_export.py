"""Per-clip deliverables for later editing: real / ghost / split mp4s, silhouette PNGs and a
JSON of per-frame positions and caption fields."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from vbghost.geometry.court import apply_h, world_to_canonical
from vbghost.viz import video_draw as vd
from vbghost.viz.video import (BAR_H, FREEZE_FRAMES, VideoWriter, caption, disclaimer,
                               render_overlay)
from vbghost.viz.video_scene import DIGGERS, TRACK_T0, TRACK_T1, ClipScene
from vbghost.viz.video_geom import smooth_track
from vbghost.viz.video_seg import place_mask

SPLIT_SIZE = (1920, 1080)


def letterbox(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Fit ``img`` into ``size`` (w, h) keeping aspect, centred on black."""
    w, h = size
    s = min(w / img.shape[1], h / img.shape[0])
    nw, nh = int(round(img.shape[1] * s)), int(round(img.shape[0] * s))
    out = np.zeros((h, w, 3), np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


SPLIT_INSET_SCALE = 1.6  # court inset enlarged on the split halves
SPLIT_GAP = 4  # dark divider between halves (px)


def crop_centres(sc: ClipScene, sigma: float = 3.0) -> np.ndarray:
    """Per-frame [T] image x the split crops centre on: mean x of the digger feet (tracked
    floor points), the ball and (after contact) the landing point, temporally smoothed; untracked frames interpolate, and a
    clip without any point centres on the frame."""
    T = len(sc.images)
    w = next(im for im in sc.images if im is not None).shape[1]
    raw = np.full((T, 2), np.nan)
    for t in sc.frames:
        tt = min(max(t, TRACK_T0), TRACK_T1)
        xs = [apply_h(sc.Hinv[t], sc.actual[j, tt])[0] for j in range(len(DIGGERS))
              if np.isfinite(sc.actual[j, tt]).all()]
        if np.isfinite(sc.ball[t]).all():
            xs.append(float(sc.ball[t][0]))
        land = sc.arc.land if sc.arc is not None else sc.arrival
        if land is not None and t >= sc.c and np.isfinite(land).all():
            xs.append(float(apply_h(sc.Hinv[t], land)[0]))  # keep the landing in view
        xs = [x for x in xs if np.isfinite(x)]
        if xs:
            raw[t] = [float(np.mean(xs)), 0.0]
    sm = smooth_track(raw, sigma)[:, 0]
    ok = np.isfinite(sm)
    if not ok.any():
        return np.full(T, w / 2)
    return np.interp(np.arange(T), np.flatnonzero(ok), sm[ok])


def crop_to(img: np.ndarray, size: tuple[int, int], cx: float | None = None) -> np.ndarray:
    """Full-height crop of ``img`` with the aspect of ``size`` (w, h), horizontally centred
    on ``cx`` (clamped inside the image), resized to ``size``."""
    w, h = size
    H, W = img.shape[:2]
    cw = min(W, int(round(H * w / h)))
    cx = W / 2 if cx is None or not np.isfinite(cx) else cx
    x1 = int(round(min(max(cx - cw / 2, 0), W - cw)))
    return cv2.resize(img[:, x1:x1 + cw], (w, h), interpolation=cv2.INTER_AREA
                      if cw > w else cv2.INTER_CUBIC)


def split_frame(real: np.ndarray, ghost: np.ndarray, bar: np.ndarray,
                size: tuple[int, int] = SPLIT_SIZE, cx: float | None = None,
                inset=None, contact: bool = False) -> np.ndarray:
    """Side-by-side REAL | GHOST halves, each a full-height crop centred on image x ``cx``
    filling (w/2) x (h - caption height); labels on top, caption strip below. ``inset``
    (optional callable ``img, origin -> img``) draws the court inset on the ghost half."""
    w, h = size
    bar = bar if bar.shape[1] == w else letterbox(bar, (w, int(round(bar.shape[0] * w / bar.shape[1]))))
    half_h, half_w = h - bar.shape[0], w // 2
    halves = []
    for img, text, bg in ((real, "REAL", (60, 60, 60)), (ghost, "GHOST", vd.ACCENT)):
        half = crop_to(img, (half_w, half_h), cx)
        half = vd.pill(half, text, (14, 12), 24, vd.WHITE, bg)
        if contact:
            half = vd.pill(half, "CONTACT", (14 + vd.text_width(text, 24, True) + 34, 12), 24,
                           vd.WHITE, vd.ACCENT)
        halves.append(half)
    if inset is not None:
        iw, _ = vd.inset_size(SPLIT_INSET_SCALE)
        halves[1] = inset(halves[1], (half_w - iw - 12, 12))
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[:half_h, :half_w] = halves[0]
    canvas[:half_h, half_w:2 * half_w] = halves[1]
    canvas[:half_h, half_w - SPLIT_GAP // 2:half_w + SPLIT_GAP // 2] = 0
    canvas[half_h:, :bar.shape[1]] = bar[:h - half_h]
    return canvas


def _inset_fn(sc: ClipScene, t: int):
    tt = min(max(t, TRACK_T0), TRACK_T1)
    a = [(k, sc.actual[j, tt]) for j, k in enumerate(DIGGERS)] if t >= TRACK_T0 else []
    g = [(k, sc.ghost[j, t]) for j, k in enumerate(DIGGERS)] if t >= TRACK_T0 else []
    arr = sc.arrival if sc.arr_idx is not None and t >= sc.arr_idx else None
    return lambda img, origin: vd.draw_inset(img, origin, a, g, sc.attacker, arr,
                                             scale=SPLIT_INSET_SCALE)


def write_clip_variants(sc: ClipScene, title: str, out_dir: Path, title_card: np.ndarray
                        ) -> tuple[list[np.ndarray], str]:
    """Write real.mp4, ghost.mp4 (full frame, with caption) and split.mp4 (1920x1080) with
    identical timing. Returns the ghost frames (for the reel / GIF) and the codec name."""
    out_dir.mkdir(parents=True, exist_ok=True)
    size = (title_card.shape[1], title_card.shape[0])
    n_title = 15
    writers = {m: VideoWriter(out_dir / f"{m}.mp4", size) for m in ("real", "ghost")}
    writers["split"] = VideoWriter(out_dir / "split.mp4", SPLIT_SIZE)
    for m in ("real", "ghost"):
        writers[m].write_all([title_card] * n_title)
    writers["split"].write_all([letterbox(title_card, SPLIT_SIZE)] * n_title)
    ghost_frames: list[np.ndarray] = []
    cxs = crop_centres(sc)
    for t in sc.frames:
        bar = caption(sc, t, size[0], title)
        real_np = render_overlay(sc, t, "real", contact_pill=False)
        real = render_overlay(sc, t, "real") if t == sc.c else real_np
        ghost = render_overlay(sc, t, "ghost")
        fr, fg = np.vstack([real, bar]), np.vstack([ghost, bar])
        sp = split_frame(real_np,
                         render_overlay(sc, t, "ghost", inset=False, contact_pill=False),
                         caption(sc, t, SPLIT_SIZE[0], title), cx=float(cxs[t]),
                         inset=_inset_fn(sc, t), contact=t == sc.c)
        for _ in range(FREEZE_FRAMES if t == sc.c else 1):
            writers["real"].write(fr)
            writers["ghost"].write(fg)
            writers["split"].write(sp)
            ghost_frames.append(fg)
    codec = writers["ghost"].codec
    for wr in writers.values():
        wr.close()
    return ghost_frames, codec


def export_masks(sc: ClipScene, out_dir: Path) -> int:
    """RGBA cutouts of each real digger per tracked frame (alpha = silhouette mask),
    ``masks/<k>_<t:02d>.png``; returns the number written."""
    mdir = out_dir / "masks"
    mdir.mkdir(parents=True, exist_ok=True)
    n = 0
    for j, k in enumerate(DIGGERS):
        for t in range(TRACK_T0, TRACK_T1 + 1):
            canon, box, img = sc.masks[j][t - TRACK_T0], sc.boxes[j, t], sc.images[t]
            if canon is None or img is None or not np.isfinite(box).all():
                continue
            x1, y1 = int(box[0]), int(box[1])
            m = place_mask(canon, box[2] - box[0], box[3] - box[1])
            crop = img[max(y1, 0):y1 + m.shape[0], max(x1, 0):x1 + m.shape[1]]
            m = m[:crop.shape[0], :crop.shape[1]]
            rgba = np.dstack([crop, (m * 255).astype(np.uint8)])
            if cv2.imwrite(str(mdir / f"{k}_{t:02d}.png"), rgba):
                n += 1
    return n


def _pts(a: np.ndarray) -> list:
    return [None if not np.isfinite(p).all() else [round(float(v), 3) for v in p] for p in a]


def export_json(sc: ClipScene, out_dir: Path, caption_fields: dict) -> Path:
    """Per-frame world / canonical / image positions of actual and ghost diggers, ball
    pixels, contact frame and caption fields."""
    frames = []
    for t in range(len(sc.images)):
        ok = t in sc.frames
        rec: dict = {"index": t, "rendered": ok, "ball_px": _pts(sc.ball[t:t + 1])[0]}
        for j, k in enumerate(DIGGERS):
            for name, arr in (("actual", sc.actual), ("ghost", sc.ghost)):
                p = arr[j, t]
                rec[f"{name}_{k}_world"] = _pts(p[None])[0]
                rec[f"{name}_{k}_dw"] = _pts(world_to_canonical(p, sc.attack_from)[None])[0]
                rec[f"{name}_{k}_px"] = (_pts(apply_h(sc.Hinv[t], p)[None])[0]
                                         if ok and np.isfinite(p).all() else None)
        frames.append(rec)
    doc = {"vid": sc.vid, "clip": sc.clip, "contact_index": sc.c, "arrival_index": sc.arr_idx,
           "attack_from": sc.attack_from, "zone": sc.zone, "radius_m": sc.radius,
           "tracked_indices": [TRACK_T0, TRACK_T1], "freeze_frames_at_contact": FREEZE_FRAMES,
           "caption_bar_px": BAR_H, "disclaimer": disclaimer(sc.kind), "ghost_kind": sc.kind,
           "ghost_moves": list(sc.ghost_moves), "gap_m": list(sc.gap) if sc.gap else None, "caption": caption_fields,
           "arrival_world": _pts(sc.arrival[None])[0] if sc.arrival is not None else None,
           "predicted_landing_world": (_pts(sc.arc.land[None])[0] if sc.arc is not None else None),
           "frames": frames}
    path = out_dir / "positions.json"
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path
