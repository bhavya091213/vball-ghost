"""Fast per-clip court homographies (frame window 8..32 only).

Same recipe as the original ``scripts/run_court.py`` pipeline (line-hypothesis
registration of a key frame, ORB frame-to-frame propagation, line refinement of every
5th frame, temporal smoothing) with the work cut down to what downstream uses:

- only frame indices ``LO..HI`` (8..32) are read and processed; indices outside copy
  the nearest computed frame (H, ok, score);
- key frame 20 first; 10 and 30 only when its score is below ``GOOD_SCORE``;
- the previous clip of the same video can be passed as a prior: it is refined on this
  clip's frame-20 lines and accepted when its score reaches ``GOOD_SCORE`` (the same
  bar that ends the key-frame search), skipping the hypothesis search;
- line evidence is computed once per frame and ORB features once per frame.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vbghost.cv.court_lines import floor_mask, foot_points, register_frame
from vbghost.geometry import homography as hg

T = 41
LO, HI = 8, 32                 # inclusive window of frame indices that are computed
NET_KPTS = [2, 7, 12, 13]      # keypoint-model points on the centre line / net (X=9)
KEY_FRAMES = (20, 10, 30)
GOOD_SCORE = 0.60              # stop searching key frames / accept the prior
OK_THRESHOLD = 0.40
FRAME_THRESHOLD = 0.25
EVAL_EVERY = 5
ORB_FEATURES = 2000
ORB_WIDTH = 960


def frame_paths(frames_root: Path, vid: int, clip: int) -> list[Path]:
    """Paths of the frames this module reads (indices LO..HI)."""
    d = frames_root / str(vid) / str(clip)
    return [d / f"{clip - 20 + i}.jpg" for i in range(LO, HI + 1)]


def _boxes_for(boxes: dict[int, np.ndarray], frame: int) -> np.ndarray | None:
    if not boxes:
        return None
    return boxes[min(boxes, key=lambda f: abs(f - frame))]


class _Orb:
    """ORB keypoints computed once per frame (downscaled grey, players masked)."""

    def __init__(self, n_features: int = ORB_FEATURES, max_width: int = ORB_WIDTH) -> None:
        self.orb = cv2.ORB_create(n_features, fastThreshold=10)
        self.max_width = max_width

    def detect(self, img: np.ndarray, mask: np.ndarray) -> tuple[list, np.ndarray | None, float]:
        f = min(1.0, self.max_width / img.shape[1])
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if f < 1.0:
            g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        k, d = self.orb.detectAndCompute(g, mask)
        return k, d, f


def _pair_h(a: tuple, b: tuple) -> np.ndarray | None:
    """Image homography frame a -> frame b from cached ORB features (as hg.frame_to_frame)."""
    ka, da, f = a
    kb, db, _ = b
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 30:
        return None
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    G, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0 * f, maxIters=3000)
    if G is None:
        return None
    S = np.diag([f, f, 1.0])
    return hg.normalize_h(np.linalg.inv(S) @ G @ S)


def _empty() -> dict[str, np.ndarray]:
    return {"H": np.full((T, 3, 3), np.nan), "ok": np.zeros(T, bool), "score": np.zeros(T),
            "ref_score": np.float64(0.0), "ref_index": np.int64(-1)}


def _fill_outside(H: np.ndarray, ok: np.ndarray, score: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copy frames LO / HI to the indices outside the computed window."""
    idx = np.clip(np.arange(T), LO, HI)
    return H[idx].copy(), ok[idx].copy(), score[idx].copy()


def process_clip_fast(imgs: dict[int, np.ndarray], boxes: dict[int, np.ndarray], clip: int,
                      kp_model, prior: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """``imgs``: frame index (LO..HI) -> BGR image. ``prior``: image->world H of a
    previous clip of the same video (frame 20), or None. Returns the court artefact
    (H [41,3,3], ok [41], score [41], ref_score, ref_index, prior_used)."""
    fid = lambda i: clip - 20 + i  # noqa: E731
    evs: dict[int, hg.LineEvidence] = {}

    def ev_of(i: int) -> hg.LineEvidence:
        if i not in evs:
            b = _boxes_for(boxes, fid(i))
            evs[i] = hg.LineEvidence.from_image(imgs[i], b, floor_mask(imgs[i], foot_points(b)))
        return evs[i]

    kps: dict[int, np.ndarray] = {}

    def net_of(i: int) -> np.ndarray:
        if i not in kps:
            kps[i] = kp_model.predict([imgs[i]])[0].kpts[NET_KPTS, :2]
        return kps[i]

    best: tuple[np.ndarray | None, float, int] = (None, 0.0, -1)
    prior_used = False
    if prior is not None and 20 in imgs:
        b = _boxes_for(boxes, fid(20))
        Hp = hg.refine_to_lines(prior, ev_of(20))
        sp, _ = hg.court_score(Hp, ev_of(20), foot_points(b), net_pts=net_of(20))
        if sp >= GOOD_SCORE:
            best, prior_used = (Hp, sp, 20), True
    if not prior_used:
        for i in KEY_FRAMES:
            if i not in imgs:
                continue
            Hi, s, _ = register_frame(imgs[i], _boxes_for(boxes, fid(i)), ev=ev_of(i), net_pts=net_of(i))
            if Hi is not None and s > best[1]:
                best = (Hi, s, i)
            if best[1] > GOOD_SCORE:
                break
    H_ref, s_ref, ref = best
    if H_ref is None:
        out = _empty()
        out["prior_used"] = np.bool_(False)
        return out

    win = list(range(LO, HI + 1))
    orb = _Orb()
    shape = imgs[ref].shape[:2]
    feats = {i: orb.detect(imgs[i], hg.player_free_mask(shape, _boxes_for(boxes, fid(i))))
             for i in win if i in imgs}
    pair = [(_pair_h(feats[i], feats[i + 1]) if i in feats and i + 1 in feats else None)
            for i in win[:-1]]
    chain = hg.chain_homographies(H_ref, ref - LO, pair)  # indices relative to LO
    net_ref = net_of(ref)
    n = len(win)
    H = np.full((n, 3, 3), np.nan)
    score = np.zeros(n)
    evaluated = np.zeros(n, bool)
    for j, Hc in enumerate(chain):
        i = win[j]
        if Hc is None or i not in imgs:
            continue
        H[j] = Hc
        if i % EVAL_EVERY and i != 20:
            continue
        evaluated[j] = True
        ev = ev_of(i)
        feet = foot_points(_boxes_for(boxes, fid(i)))
        Hr = hg.refine_to_lines(Hc, ev, iters=3, radii=(8, 5, 4))
        net_i = hg.apply_h(np.linalg.inv(Hc) @ H_ref, net_ref)
        s_r, _ = hg.court_score(Hr, ev, feet, net_pts=net_i)
        s_c, _ = hg.court_score(Hc, ev, feet, net_pts=net_i)
        H[j], score[j] = (Hr, s_r) if s_r >= s_c else (Hc, s_c)
    ev_idx = np.flatnonzero(evaluated)
    if len(ev_idx):
        near = ev_idx[np.argmin(np.abs(np.arange(n)[:, None] - ev_idx[None]), axis=1)]
        score = np.where(evaluated, score, np.where(np.isfinite(H[:, 0, 0]), score[near], 0.0))
    good = np.isfinite(H[:, 0, 0]) & (score >= FRAME_THRESHOLD)
    Hs = hg.smooth_homographies(H, good, sigma=1.5) if good.any() else H
    ok = np.isfinite(Hs[:, 0, 0]) & (s_ref >= OK_THRESHOLD) & good.any()
    score = np.where(np.isfinite(Hs[:, 0, 0]), np.minimum(score, s_ref), 0.0)
    full_H, full_ok, full_s = (np.full((T, 3, 3), np.nan), np.zeros(T, bool), np.zeros(T))
    full_H[LO:HI + 1], full_ok[LO:HI + 1], full_s[LO:HI + 1] = Hs, ok, score
    full_H, full_ok, full_s = _fill_outside(full_H, full_ok, full_s)
    return {"H": full_H, "ok": full_ok, "score": full_s, "ref_score": np.float64(s_ref),
            "ref_index": np.int64(ref), "prior_used": np.bool_(prior_used)}
