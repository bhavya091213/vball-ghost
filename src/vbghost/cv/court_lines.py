"""Classical court registration from white lines (no learned model).

Recipe: white-line mask -> Hough segments -> cluster into infinite lines -> split into
"long" lines (sidelines, roughly horizontal in a sideline view) and "transverse" lines
(end / attack / centre lines) -> enumerate assignments of 2 long + 2 transverse lines to
template lines -> homography from the 4 intersections -> score by line overlap -> refine.
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from vbghost.geometry.homography import (
    LineEvidence, court_score, net_term, is_plausible, line_score, normalize_h, refine_to_lines,
    white_line_mask)

TRANSVERSE_X = (0.0, 6.0, 9.0, 12.0, 18.0)
LONG_Y = (0.0, 9.0)


def foot_points(player_boxes: np.ndarray | None) -> np.ndarray | None:
    """Bottom-centres [N,2] of player boxes [N,4] (x1, y1, x2, y2)."""
    if player_boxes is None or len(player_boxes) == 0:
        return None
    b = np.asarray(player_boxes, np.float64)
    return np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]


def floor_mask(img_bgr: np.ndarray, feet: np.ndarray | None, n_colours: int = 3,
               lab_tol: float = 18.0) -> np.ndarray | None:
    """uint8 mask (255) of floor-coloured pixels, white lines inside the floor included.

    Floor colours are learnt from pixels just below the players' feet (k-means in Lab);
    the mask is closed so that thin lines inside the floor are covered, then slightly
    grown by ~2.5% of the width so the boundary lines are included."""
    if feet is None or len(feet) < 3:
        return None
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    samples = []
    r = max(3, w // 160)
    for x, y in feet.astype(int):
        y0, y1, x0, x1 = min(max(y + 2, 0), h - 1), min(y + 2 + r, h), max(x - 3 * r, 0), min(x + 3 * r, w)
        if y1 > y0 and x1 > x0:
            samples.append(lab[y0:y1, x0:x1].reshape(-1, 3))
    if not samples:
        return None
    S = np.concatenate(samples)
    k = min(n_colours, len(S))
    _, lbl, C = cv2.kmeans(S, k, None, (cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 20, 1.0),
                           3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lbl.ravel(), minlength=k)
    C = C[counts >= 0.15 * len(S)]
    d2 = np.min(np.stack([((lab - c) ** 2).sum(axis=2) for c in C]), axis=0) if len(C) else np.full(lab.shape[:2], np.inf)
    m = (d2 < lab_tol ** 2).astype(np.uint8) * 255
    kc = max(15, (w // 60) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    # keep the largest blobs only (the court), then grow so boundary lines are included
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        big = 1 + np.argsort(-st[1:, cv2.CC_STAT_AREA])[:2]
        big = big[st[big, cv2.CC_STAT_AREA] > 0.02 * h * w]
        m = np.isin(lab_cc, big).astype(np.uint8) * 255
    kd = max(21, (w // 40) | 1)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))


def _line_params(seg: np.ndarray) -> tuple[float, float]:
    """(theta, rho) normal form of the infinite line through a segment."""
    x1, y1, x2, y2 = seg
    theta = np.arctan2(x2 - x1, -(y2 - y1))  # normal angle
    if theta < 0:
        theta += np.pi
    rho = x1 * np.cos(theta) + y1 * np.sin(theta)
    return float(theta), float(rho)


def cluster_lines(segs: np.ndarray, ang_tol: float = np.deg2rad(2.0),
                  rho_tol: float = 10.0) -> list[tuple[np.ndarray, float]]:
    """Merge collinear segments. Returns [(homogeneous line [3], support length)]."""
    order = np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))
    groups: list[list[int]] = []
    params: list[tuple[float, float]] = []
    for i in order:
        th, rh = _line_params(segs[i])
        for g, (t0, r0) in zip(groups, params):
            dth = abs(th - t0)
            same = (dth < ang_tol and abs(rh - r0) < rho_tol) or \
                   (abs(dth - np.pi) < ang_tol and abs(rh + r0) < rho_tol)
            if same:
                g.append(i)
                break
        else:
            groups.append([i])
            params.append((th, rh))
    out = []
    for g in groups:
        pts = segs[g].reshape(-1, 2)
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        line = np.cross([x0, y0, 1.0], [x0 + vx, y0 + vy, 1.0])
        length = float(np.sum(np.hypot(segs[g, 2] - segs[g, 0], segs[g, 3] - segs[g, 1])))
        out.append((line / np.linalg.norm(line[:2]), length))
    return out


def _split(lines: list[tuple[np.ndarray, float]], max_long_deg: float = 25.0
           ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    long_, trans = [], []
    for ln, _ in sorted(lines, key=lambda t: -t[1]):
        ang = np.degrees(np.arctan2(-ln[0], ln[1]))  # direction angle of the line
        ang = (ang + 90) % 180 - 90
        (long_ if abs(ang) < max_long_deg else trans).append(ln)
    return long_[:6], trans[:7]


def _world_line(x: float | None = None, y: float | None = None) -> np.ndarray:
    return np.array([1.0, 0.0, -x]) if x is not None else np.array([0.0, 1.0, -y])


def _x_at(line: np.ndarray, y: float) -> float:
    return float(-(line[1] * y + line[2]) / line[0]) if abs(line[0]) > 1e-9 else 1e9


def _y_at(line: np.ndarray, x: float) -> float:
    return float(-(line[0] * x + line[2]) / line[1]) if abs(line[1]) > 1e-9 else 1e9


def hypotheses(long_: list[np.ndarray], trans: list[np.ndarray], img_w: int, img_h: int
               ) -> list[np.ndarray]:
    """Plausible image->world homographies from 2 long + 2 transverse lines.

    Ordering is fixed by the image: the lower long line is the near sideline (Y=0) and
    the left transverse line gets the smaller X, so mirrored solutions never arise."""
    out = []
    for la, lb in itertools.combinations(long_, 2):
        near, far = (la, lb) if _y_at(la, img_w / 2) > _y_at(lb, img_w / 2) else (lb, la)
        for ta, tb in itertools.combinations(trans, 2):
            ym = img_h * 0.6
            left, right = (ta, tb) if _x_at(ta, ym) < _x_at(tb, ym) else (tb, ta)
            img_pts = np.array([np.cross(l, t) for l in (near, far) for t in (left, right)])
            if np.any(np.abs(img_pts[:, 2]) < 1e-9):
                continue
            img_pts = img_pts[:, :2] / img_pts[:, 2:]
            if np.any(np.abs(img_pts) > 20 * max(img_w, img_h)):
                continue
            for xa, xb in itertools.combinations(TRANSVERSE_X, 2):
                w = np.array([(xa, 0.0), (xb, 0.0), (xa, 9.0), (xb, 9.0)], np.float64)
                H = cv2.getPerspectiveTransform(img_pts.astype(np.float32), w.astype(np.float32))
                if H is not None and is_plausible(H, img_w, img_h):
                    out.append(normalize_h(H))
    return out


def register_frame(img_bgr: np.ndarray, player_boxes: np.ndarray | None = None,
                   ev: LineEvidence | None = None, top_k: int = 40, n_refine: int = 6,
                   net_pts: np.ndarray | None = None
                   ) -> tuple[np.ndarray | None, float, dict[str, float]]:
    """Best line-based registration of one frame -> (H or None, score 0..1, score terms).
    ``player_boxes`` [N,4] are masked out of the line evidence and their bottom-centres
    are used as the feet-inside-court term."""
    h, w = img_bgr.shape[:2]
    feet = foot_points(player_boxes)
    ev = ev or LineEvidence.from_image(img_bgr, player_boxes, floor_mask(img_bgr, feet))
    lines = cluster_lines(ev.segments) if len(ev.segments) else []
    long_, trans = _split(lines)
    if len(long_) < 2 or len(trans) < 2:
        return None, 0.0, {}
    hyps = hypotheses(long_, trans, w, h)
    if not hyps:
        return None, 0.0, {}
    cheap = sorted(((line_score(H, ev) * net_term(H, net_pts), i) for i, H in enumerate(hyps)), reverse=True)[:top_k]
    full = sorted(((court_score(hyps[i], ev, feet, net_pts=net_pts)[0], i) for _, i in cheap), reverse=True)
    best, best_s, best_t = None, 0.0, {}
    for _, i in full[:n_refine]:
        Hr = refine_to_lines(hyps[i], ev)
        sr, terms = court_score(Hr, ev, feet, net_pts=net_pts)
        if sr > best_s:
            best, best_s, best_t = Hr, sr, terms
    return best, best_s, best_t


__all__ = ["register_frame", "cluster_lines", "hypotheses", "white_line_mask"]
