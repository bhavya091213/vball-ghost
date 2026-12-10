"""Image <-> court-floor homographies: fitting, scoring against white lines, refinement,
frame-to-frame propagation and temporal smoothing.

World frame (see docs/pipeline-contract.md): X 0..18 along the court (net at X=9),
Y 0..9 across, Y=0 is the near sideline. ``H`` maps image pixels -> world metres.
All functions are pure (inputs are never mutated).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

COURT_LENGTH = 18.0
COURT_WIDTH = 9.0

# Court lines as world segments ((X0, Y0), (X1, Y1)).
COURT_LINES: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "near_side": ((0.0, 0.0), (18.0, 0.0)),
    "far_side": ((0.0, 9.0), (18.0, 9.0)),
    "left_end": ((0.0, 0.0), (0.0, 9.0)),
    "right_end": ((18.0, 0.0), (18.0, 9.0)),
    "centre": ((9.0, 0.0), (9.0, 9.0)),
    "left_attack": ((6.0, 0.0), (6.0, 9.0)),
    "right_attack": ((12.0, 0.0), (12.0, 9.0)),
}

# The 10 line intersections of the court template (X, Y): near row then far row.
COURT_POINTS = np.array(
    [(x, y) for y in (0.0, 9.0) for x in (0.0, 6.0, 9.0, 12.0, 18.0)], dtype=np.float64)


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to [N,2] points. Returns [N,2] (NaN where w ~ 0)."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    q = np.concatenate([p, np.ones((len(p), 1))], axis=1) @ np.asarray(H, dtype=np.float64).T
    w = q[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = q[:, :2] / w
    out[np.abs(w[:, 0]) < 1e-12] = np.nan
    return out


def normalize_h(H: np.ndarray) -> np.ndarray:
    """Scale a homography so that H[2,2] == 1 (or its Frobenius norm is 1)."""
    H = np.asarray(H, dtype=np.float64)
    s = H[2, 2] if abs(H[2, 2]) > 1e-12 else np.linalg.norm(H)
    return H / s


def sample_court_lines(step: float = 0.25, margin: float = 0.0) -> np.ndarray:
    """Dense world points [N,2] along all court lines (optionally extended by ``margin``).
    Cached; the returned array is read-only."""
    return _sample_court_lines_cached(float(step), float(margin))


@lru_cache(maxsize=32)
def _sample_court_lines_cached(step: float, margin: float) -> np.ndarray:
    pts = []
    for (x0, y0), (x1, y1) in COURT_LINES.values():
        a = np.array([x0, y0]); b = np.array([x1, y1])
        d = (b - a) / np.linalg.norm(b - a)
        a, b = a - d * margin, b + d * margin
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        pts.append(a + t * (b - a))
    out = np.concatenate(pts)
    out.setflags(write=False)
    return out


_MIDS = np.array([(9.0, 0.0), (9.0, 9.0), (0.0, 4.5), (18.0, 4.5)])


def is_plausible(H: np.ndarray, img_w: int, img_h: int) -> bool:
    """Cheap geometric sanity: finite, orientation-preserving layout, court visible-ish.

    Checks: the near sideline (Y=0) is lower in the image than the far one, X grows
    left->right, the court's image is convex (no horizon crossing) and its projection
    overlaps the frame.
    """
    if H is None or not np.all(np.isfinite(H)):
        return False
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False
    corners = np.array([(0, 0), (18, 0), (18, 9), (0, 9)], dtype=np.float64)
    # all court corners must be in front of the camera (same sign of w)
    q = np.concatenate([corners, np.ones((4, 1))], axis=1) @ Hi.T
    if not (np.all(q[:, 2] > 0) or np.all(q[:, 2] < 0)):
        return False
    c = q[:, :2] / q[:, 2:3]
    near_mid, far_mid, left_mid, right_mid = apply_h(Hi, _MIDS)
    if not (near_mid[1] > far_mid[1] and right_mid[0] > left_mid[0]):
        return False
    if not cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2)):
        return False
    xs, ys = c[:, 0], c[:, 1]
    span = max(img_w, img_h) * 6
    if np.any(np.abs(c) > span):
        return False
    return bool(xs.max() > 0 and xs.min() < img_w and ys.max() > 0 and ys.min() < img_h)


# --------------------------------------------------------------------------- line mask
def white_line_mask(img_bgr: np.ndarray, kernel: int | None = None) -> np.ndarray:
    """Binary mask (uint8 0/255) of thin bright low-saturation structures (court lines)."""
    h, w = img_bgr.shape[:2]
    k = kernel or max(9, int(round(w / 80)) | 1)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    tophat = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, se)
    m = (tophat > 22) & (hsv[..., 1] < 100) & (v > 110)
    m = m.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m


def line_distance_map(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to nearest line pixel and the (x, y) of that pixel, per image pixel."""
    inv = np.where(mask > 0, 0, 255).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(
        inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(inv == 0)
    lut = np.zeros((labels.max() + 1, 2), np.float32)
    lab_at = labels[ys, xs]
    lut[lab_at] = np.c_[xs, ys]
    return dist, lut[labels]


def long_segments(mask: np.ndarray) -> np.ndarray:
    """Straight segments [N,4] (x1,y1,x2,y2) of the line mask via probabilistic Hough."""
    w = mask.shape[1]
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=40,
                           minLineLength=int(w * 0.04), maxLineGap=int(w * 0.02))
    return np.zeros((0, 4)) if segs is None else segs.reshape(-1, 4).astype(np.float64)


@dataclass(frozen=True)
class LineEvidence:
    """Pre-computed per-frame line evidence for scoring/refinement."""
    dist: np.ndarray       # [h,w] float32 distance to nearest line pixel
    nearest: np.ndarray    # [h,w,2] float32 nearest line pixel (x, y)
    shape: tuple[int, int]
    segments: np.ndarray   # [N,4] long straight segments of the line mask
    strong_pts: np.ndarray  # [M,2] pixels sampled along the long segments

    @staticmethod
    def from_image(img_bgr: np.ndarray, player_boxes: np.ndarray | None = None,
                   region: np.ndarray | None = None) -> "LineEvidence":
        """``region``: optional uint8 mask (255 = floor) restricting the line evidence."""
        m = white_line_mask(img_bgr)
        if region is not None:
            m = np.where(region > 0, m, 0).astype(np.uint8)
        if player_boxes is not None and len(player_boxes):
            m = m.copy()
            for x1, y1, x2, y2 in np.asarray(player_boxes, dtype=int):
                m[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 0
        d, n = line_distance_map(m)
        segs = long_segments(m)
        pts = [np.linspace(s[:2], s[2:], max(2, int(np.hypot(*(s[2:] - s[:2])) // 4)))
               for s in segs]
        strong = np.concatenate(pts) if pts else np.zeros((0, 2))
        return LineEvidence(d, n, m.shape[:2], segs, strong)


def feet_inside(H: np.ndarray, feet: np.ndarray | None, margin: float = 1.0) -> float:
    """Fraction of image foot points [N,2] that map inside the court +/- margin (NaN if none)."""
    if feet is None or len(feet) == 0:
        return float("nan")
    w = apply_h(H, feet)
    ok = (w[:, 0] > -margin) & (w[:, 0] < COURT_LENGTH + margin) & \
         (w[:, 1] > -margin) & (w[:, 1] < COURT_WIDTH + margin)
    return float(ok.mean())


def net_term(H: np.ndarray, net_pts: np.ndarray | None, sigma_m: float = 1.0) -> float:
    """Agreement of image points known to lie on the centre line (X=9; e.g. the
    keypoint model's net/centre-line points) with the hypothesis. 1 when unknown."""
    if net_pts is None or len(net_pts) == 0:
        return 1.0
    x = apply_h(H, net_pts)[:, 0]
    x = x[np.isfinite(x)]
    return float(np.exp(-0.5 * (np.median(x - 9.0) / sigma_m) ** 2)) if len(x) else 1.0


def court_score(H: np.ndarray, ev: LineEvidence, feet: np.ndarray | None = None,
                tol_px: float = 4.0, net_pts: np.ndarray | None = None
                ) -> tuple[float, dict[str, float]]:
    """Combined registration quality in 0..1 and its terms.

    precision: fraction of the projected (visible) template line samples on a white line.
    recall:    fraction of long straight white-line pixels explained by the template.
    feet:      fraction of player feet inside the court (1 m margin).
    net:       centre-line agreement of known net points (see ``net_term``).
    score = precision * recall**0.5 * feet * net (missing terms count as 1).
    """
    terms = {"precision": 0.0, "recall": 0.0, "feet": 0.0}
    if not is_plausible(H, ev.shape[1], ev.shape[0]):
        return 0.0, terms
    _, i_pts = _visible_samples(H, ev.shape, step=0.1)
    if len(i_pts) < 30:
        return 0.0, terms
    xi = i_pts.astype(int)
    prec = float((ev.dist[xi[:, 1], xi[:, 0]] <= tol_px).mean())
    rec = 0.0
    if len(ev.strong_pts):
        canvas = np.zeros(ev.shape, np.uint8)
        Hi = np.linalg.inv(H)
        for a, b in COURT_LINES.values():
            p = apply_h(Hi, np.linspace(a, b, 40))
            p = p[np.all(np.isfinite(p), 1) & np.all(np.abs(p) < 1e5, 1)]
            if len(p) > 1:
                cv2.polylines(canvas, [p.astype(np.int32)], False, 255, int(2 * tol_px + 1))
        sp = ev.strong_pts.astype(int)
        rec = float((canvas[sp[:, 1].clip(0, ev.shape[0] - 1), sp[:, 0].clip(0, ev.shape[1] - 1)] > 0).mean())
    fi = feet_inside(H, feet)
    fterm = 1.0 if np.isnan(fi) else fi
    nterm = net_term(H, net_pts)
    terms = {"precision": prec, "recall": rec, "feet": fterm, "net": nterm}
    return prec * np.sqrt(rec) * fterm * nterm, terms


def _visible_samples(H: np.ndarray, shape: tuple[int, int], step: float = 0.2,
                     occluder: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """World samples on court lines and their image positions, kept if inside the frame."""
    w_pts = sample_court_lines(step)
    i_pts = apply_h(np.linalg.inv(H), w_pts)
    h, w = shape
    ok = np.all(np.isfinite(i_pts), axis=1)
    ok &= (i_pts[:, 0] >= 1) & (i_pts[:, 0] < w - 1) & (i_pts[:, 1] >= 1) & (i_pts[:, 1] < h - 1)
    if occluder is not None and ok.any():
        xi = i_pts[ok].astype(int)
        keep = occluder[xi[:, 1], xi[:, 0]] == 0
        idx = np.flatnonzero(ok)
        ok[idx[~keep]] = False
    return w_pts[ok], i_pts[ok]


def line_score(H: np.ndarray, ev: LineEvidence, tol_px: float = 4.0,
               min_visible: float = 0.25) -> float:
    """Fraction of visible template line samples lying within ``tol_px`` of a line pixel,
    discounted when less than ``min_visible`` of the template is in view. 0..1."""
    if not is_plausible(H, ev.shape[1], ev.shape[0]):
        return 0.0
    total = len(sample_court_lines(0.2))
    w_pts, i_pts = _visible_samples(H, ev.shape)
    if len(i_pts) < 20:
        return 0.0
    xi = i_pts.astype(int)
    hit = ev.dist[xi[:, 1], xi[:, 0]] <= tol_px
    vis = len(i_pts) / total
    return float(hit.mean() * min(1.0, vis / min_visible))


def refine_to_lines(H: np.ndarray, ev: LineEvidence, iters: int = 8,
                    radii: tuple[float, ...] = (20, 12, 8, 5, 4, 3, 3, 3)) -> np.ndarray:
    """Iterative closest-line-point refinement of an image->world homography."""
    Hc = normalize_h(H)
    for it in range(iters):
        r = radii[min(it, len(radii) - 1)]
        w_pts, i_pts = _visible_samples(Hc, ev.shape)
        if len(i_pts) < 12:
            break
        xi = i_pts.astype(int)
        d = ev.dist[xi[:, 1], xi[:, 0]]
        sel = d <= r
        if sel.sum() < 12:
            break
        tgt = ev.nearest[xi[sel, 1], xi[sel, 0]].astype(np.float64)
        # need spread in two directions: at least points from 2 lines along X and Y
        G, inl = cv2.findHomography(tgt, w_pts[sel], cv2.RANSAC, 0.15)
        if G is None or inl is None or inl.sum() < 12:
            break
        G = normalize_h(G)
        if not is_plausible(G, ev.shape[1], ev.shape[0]):
            break
        Hc = G
    return Hc


# --------------------------------------------------------------------------- fitting
def fit_from_points(img_pts: np.ndarray, world_pts: np.ndarray,
                    thresh_m: float = 0.4) -> tuple[np.ndarray | None, np.ndarray]:
    """RANSAC homography image->world from >=4 correspondences. Returns (H, inlier mask)."""
    img_pts = np.asarray(img_pts, np.float64).reshape(-1, 2)
    world_pts = np.asarray(world_pts, np.float64).reshape(-1, 2)
    if len(img_pts) < 4:
        return None, np.zeros(len(img_pts), bool)
    if len(img_pts) == 4:
        H = cv2.getPerspectiveTransform(img_pts.astype(np.float32), world_pts.astype(np.float32))
        return normalize_h(H), np.ones(4, bool)
    H, inl = cv2.findHomography(img_pts, world_pts, cv2.RANSAC, thresh_m, maxIters=2000)
    if H is None:
        return None, np.zeros(len(img_pts), bool)
    return normalize_h(H), inl.ravel().astype(bool)


def corner_error_m(H_est: np.ndarray, H_ref: np.ndarray) -> float:
    """Mean world distance (m) between court corners/net ends mapped through
    H_est o H_ref^-1 (i.e. where the estimate puts the reference court landmarks)."""
    pts = np.array([(0, 0), (18, 0), (18, 9), (0, 9), (9, 0), (9, 9)], np.float64)
    img = apply_h(np.linalg.inv(H_ref), pts)
    return float(np.nanmean(np.linalg.norm(apply_h(H_est, img) - pts, axis=1)))


# --------------------------------------------------------------------------- propagation
def frame_to_frame(img_a: np.ndarray, img_b: np.ndarray, mask_a: np.ndarray | None = None,
                   mask_b: np.ndarray | None = None, n_features: int = 2000,
                   max_width: int = 960) -> tuple[np.ndarray | None, int]:
    """Image homography G mapping pixels of frame a to frame b (ORB + RANSAC).
    ``mask_*`` are uint8 masks (255 = usable, 0 = ignore e.g. players)."""
    orb = cv2.ORB_create(n_features, fastThreshold=10)
    f = min(1.0, max_width / img_a.shape[1])
    S = np.diag([f, f, 1.0])

    def prep(im: np.ndarray, m: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
        if f < 1.0:
            g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            m = None if m is None else cv2.resize(m, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        return g, m
    ga, mask_a = prep(img_a, mask_a)
    gb, mask_b = prep(img_b, mask_b)
    ka, da = orb.detectAndCompute(ga, mask_a)
    kb, db = orb.detectAndCompute(gb, mask_b)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None, 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 30:
        return None, 0
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    G, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 2.0 * f, maxIters=3000)
    if G is None:
        return None, 0
    return normalize_h(np.linalg.inv(S) @ G @ S), int(inl.sum())


def player_free_mask(shape: tuple[int, int], boxes: np.ndarray | None, pad: int = 6) -> np.ndarray:
    """uint8 mask (255 usable) with player boxes blanked out."""
    m = np.full(shape, 255, np.uint8)
    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes, dtype=int):
            m[max(y1 - pad, 0):max(y2 + pad, 0), max(x1 - pad, 0):max(x2 + pad, 0)] = 0
    return m


def chain_homographies(H_ref: np.ndarray, ref: int, pairwise: list[np.ndarray | None]
                       ) -> list[np.ndarray | None]:
    """Given H for frame ``ref`` and pairwise image maps G[i]: frame i -> frame i+1,
    return H for every frame (None where the chain is broken)."""
    n = len(pairwise) + 1
    out: list[np.ndarray | None] = [None] * n
    out[ref] = normalize_h(H_ref)
    for i in range(ref + 1, n):
        G = pairwise[i - 1]
        out[i] = None if (out[i - 1] is None or G is None) else normalize_h(out[i - 1] @ np.linalg.inv(G))
    for i in range(ref - 1, -1, -1):
        G = pairwise[i]
        out[i] = None if (out[i + 1] is None or G is None) else normalize_h(out[i + 1] @ G)
    return out


def smooth_homographies(Hs: np.ndarray, ok: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Temporal smoothing of [T,3,3] homographies via the image positions of court
    anchor points (Gaussian-weighted, ok frames only); missing frames are interpolated.
    Returns a new [T,3,3] array (NaN everywhere if no frame is ok)."""
    T = len(Hs)
    out = np.full((T, 3, 3), np.nan)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return out
    anchors = np.array([(0, 0), (18, 0), (18, 9), (0, 9), (9, 0), (9, 9), (6, 4.5), (12, 4.5)], float)
    img = np.stack([apply_h(np.linalg.inv(Hs[i]), anchors) for i in idx])  # [K,8,2]
    t = np.arange(T)
    for j in range(T):
        wgt = np.exp(-0.5 * ((idx - t[j]) / sigma) ** 2)
        if wgt.sum() < 1e-6:
            wgt = (idx == idx[np.argmin(np.abs(idx - j))]).astype(float)
        p = np.tensordot(wgt / wgt.sum(), img, axes=1)
        H, _ = cv2.findHomography(p, anchors, 0)
        if H is not None:
            out[j] = normalize_h(H)
    return out
