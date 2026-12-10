"""Digger silhouettes for the ghost video: GrabCut inside the track box, seeded with the
pose skeleton as sure foreground; temporal smoothing; coloured compositing.

Masks are stored box-relative at a fixed canonical size so they can be averaged across
frames and re-scaled to any target box (the ghost's perspective-scaled box)."""
from __future__ import annotations

import cv2
import numpy as np

CANON = (48, 112)  # (w, h) of a box-relative mask
SKELETON = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6))
MIN_FILL, MAX_FILL = 0.12, 0.80  # plausible mask area / box area


def _seed_mask(shape: tuple[int, int], box_local: np.ndarray, kpts_local: np.ndarray | None,
               conf: float = 0.3) -> np.ndarray:
    m = np.full(shape, cv2.GC_BGD, np.uint8)
    x1, y1, x2, y2 = np.round(box_local).astype(int)
    m[max(y1, 0):y2, max(x1, 0):x2] = cv2.GC_PR_BGD
    cx, bw = (x1 + x2) / 2, x2 - x1
    m[max(y1, 0):y2, int(cx - 0.3 * bw):int(cx + 0.3 * bw) + 1] = cv2.GC_PR_FGD
    if kpts_local is not None:
        th = max(2, int(0.07 * bw))
        for a, b in SKELETON:
            pa, pb = kpts_local[a], kpts_local[b]
            if pa[2] >= conf and pb[2] >= conf:
                cv2.line(m, tuple(int(v) for v in pa[:2]), tuple(int(v) for v in pb[:2]),
                         int(cv2.GC_FGD), th)
    return m


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(mask, bool)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


def segment_box(img: np.ndarray, box: np.ndarray, kpts: np.ndarray | None,
                iters: int = 4) -> np.ndarray | None:
    """Box-relative float mask [CANON h, w] of the player in ``box`` (x1 y1 x2 y2), or None
    when GrabCut fails or the result is implausible."""
    if not np.isfinite(box).all():
        return None
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 12:
        return None
    H, W = img.shape[:2]
    pad = 0.25 * bw
    rx1, ry1 = int(max(0, x1 - pad)), int(max(0, y1 - 0.08 * bh))
    rx2, ry2 = int(min(W, x2 + pad)), int(min(H, y2 + 0.05 * bh))
    roi = img[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return None
    off = np.array([rx1, ry1, rx1, ry1], float)
    kl = None
    if kpts is not None and np.isfinite(kpts[:, :2]).all():
        kl = kpts.copy()
        kl[:, 0] -= rx1
        kl[:, 1] -= ry1
    seed = _seed_mask(roi.shape[:2], box - off, kl)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, seed, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = (seed == cv2.GC_FGD) | (seed == cv2.GC_PR_FGD)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = _largest_component(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    bx1, by1, bx2, by2 = np.round(box - off).astype(int)
    crop = fg[max(by1, 0):by2, max(bx1, 0):bx2].astype(np.float32)
    if crop.size == 0 or not MIN_FILL <= crop.mean() <= MAX_FILL:
        return None
    return cv2.resize(crop, CANON, interpolation=cv2.INTER_AREA)


def stabilise(masks: list[np.ndarray | None], radius: int = 1) -> list[np.ndarray | None]:
    """Temporal box-relative average over ``±radius`` frames; failed frames reuse the
    previous (or, at the start, the next) good mask. Returns new float masks in 0..1."""
    good = [i for i, m in enumerate(masks) if m is not None]
    if not good:
        return [None] * len(masks)
    filled: list[np.ndarray] = []
    for i, m in enumerate(masks):
        prev = [g for g in good if g <= i]
        filled.append(m if m is not None else masks[prev[-1] if prev else good[0]])
    out: list[np.ndarray | None] = []
    for i in range(len(filled)):
        win = filled[max(0, i - radius): i + radius + 1]
        out.append(np.mean(win, axis=0))
    return out


def place_mask(canon: np.ndarray, box_w: float, box_h: float) -> np.ndarray:
    """Binary mask resized to a (box_w, box_h) target, 0.5 threshold."""
    w, h = max(2, int(round(box_w))), max(4, int(round(box_h)))
    return cv2.resize(canon, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5


def blend_mask(img: np.ndarray, mask: np.ndarray, top_left: tuple[int, int],
               color: tuple[int, int, int], alpha: float, outline: tuple[int, int, int] | None,
               outline_px: int = 2, fill: bool = True,
               inner_edge: tuple[int, int, int] | None = None) -> np.ndarray:
    """Return a copy of ``img`` with ``mask`` (placed at ``top_left``, clipped to the frame)
    alpha-filled in ``color``, optionally with an ``outline_px`` ring in ``outline`` just
    outside the mask (feathered) and a 1 px ``inner_edge`` ring just inside it."""
    out = img.copy()
    H, W = img.shape[:2]
    x0, y0 = top_left
    mh, mw = mask.shape
    pad = outline_px + 2
    rx1, ry1 = max(x0 - pad, 0), max(y0 - pad, 0)
    rx2, ry2 = min(x0 + mw + pad, W), min(y0 + mh + pad, H)
    ix1, iy1, ix2, iy2 = max(x0, 0), max(y0, 0), min(x0 + mw, W), min(y0 + mh, H)
    if ix1 >= ix2 or iy1 >= iy2:
        return out
    full = np.zeros((ry2 - ry1, rx2 - rx1), np.uint8)
    full[iy1 - ry1:iy2 - ry1, ix1 - rx1:ix2 - rx1] = mask[iy1 - y0: iy2 - y0, ix1 - x0: ix2 - x0]
    sub = full.astype(bool)
    region = out[ry1:ry2, rx1:rx2]
    if fill:
        col = np.array(color, np.float32)
        region[sub] = (region[sub] * (1 - alpha) + col * alpha).astype(np.uint8)
    if inner_edge is not None:
        edge = sub & ~cv2.erode(full, np.ones((3, 3), np.uint8)).astype(bool)
        region[edge] = (region[edge] * 0.25 + np.array(inner_edge, np.float32) * 0.75).astype(np.uint8)
    if outline is not None and outline_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outline_px + 1,) * 2)
        ring = (cv2.dilate(full, k).astype(bool) & ~sub).astype(np.float32)
        a = np.clip(cv2.GaussianBlur(ring, (0, 0), 0.6) * 1.4, 0, 1)
        a[sub] = 0
        a = a[..., None]
        region[:] = (region * (1 - a) + np.array(outline, np.float32) * a).astype(np.uint8)
    return out
