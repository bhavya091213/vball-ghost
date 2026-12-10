"""Floor of the replay: player-free court texture rectified from the broadcast frames
(median over frames) and the vector court geometry drawn on top."""
from __future__ import annotations

import cv2
import numpy as np

from vbghost.geometry.court import ATTACK_LINE_X, COURT_LENGTH, COURT_WIDTH, NET_X

EXT = 3.0  # m of floor shown beyond the lines
PX_PER_M = 48.0
X0, Y0 = -EXT, -EXT
TEX_W = int(round((COURT_LENGTH + 2 * EXT) * PX_PER_M))
TEX_H = int(round((COURT_WIDTH + 2 * EXT) * PX_PER_M))


def tex_to_world() -> np.ndarray:
    """3x3: texture pixel (u, v, 1) -> floor (X, Y, 1)."""
    s = 1.0 / PX_PER_M
    return np.array([[s, 0.0, X0], [0.0, s, Y0], [0.0, 0.0, 1.0]])


def _darken(tex: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(tex, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 0.55
    hsv[..., 2] = 18 + hsv[..., 2] * 0.33
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def _edge_alpha() -> np.ndarray:
    """Fade the texture out over the extension band beyond the court lines."""
    v, u = np.mgrid[0:TEX_H, 0:TEX_W].astype(np.float32)
    X, Y = X0 + u / PX_PER_M, Y0 + v / PX_PER_M
    dx = np.maximum(np.maximum(-X, X - COURT_LENGTH), 0)
    dy = np.maximum(np.maximum(-Y, Y - COURT_WIDTH), 0)
    d = np.hypot(dx, dy)
    return 0.85 * np.clip(1.0 - d / EXT, 0, 1) ** 2.5 + 0.15 * (d == 0)


def _player_mask(shape: tuple[int, int], boxes: np.ndarray | None, t: int) -> np.ndarray:
    """uint8 mask (255 = keep) with every tracked player box at frame ``t`` blanked out."""
    m = np.full(shape, 255, np.uint8)
    if boxes is None:
        return m
    for b in boxes[:, t]:
        if np.isfinite(b).all():
            x1, y1, x2, y2 = b
            pw, ph = 0.25 * (x2 - x1), 0.05 * (y2 - y1)
            cv2.rectangle(m, (int(x1 - pw), int(y1 - ph)), (int(x2 + pw), int(y2 + 3 * ph)), 0, -1)
    return m


def build_floor_texture(images: list[np.ndarray | None], H: np.ndarray, frames: list[int],
                        boxes: np.ndarray | None = None, max_frames: int = 12
                        ) -> tuple[np.ndarray, np.ndarray]:
    """(BGR uint8 [TEX_H, TEX_W, 3], alpha float32 [TEX_H, TEX_W]) from the median of the
    rectified ``frames`` (H: image px -> world) with the tracked player ``boxes``
    [n, T, 4] masked out (unmasked median where a player never moved). Unseen floor has
    alpha 0."""
    if not frames:
        raise ValueError("no frames for the floor texture")
    if boxes is not None:
        tracked = [t for t in frames if np.isfinite(boxes[:, t]).all(axis=1).any()]
        frames = tracked or frames
    pick = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(max_frames, len(frames)))]
    stack, seen, clean = [], [], []
    A = tex_to_world()
    for t in pick:
        img = images[t]
        M = np.linalg.inv(H[t]) @ A  # texture px -> image px
        Mi = np.linalg.inv(M)
        h, w = img.shape[:2]
        warped = cv2.warpPerspective(img, Mi, (TEX_W, TEX_H), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Mi, (TEX_W, TEX_H),
                                    flags=cv2.INTER_NEAREST) > 0
        keep = cv2.warpPerspective(_player_mask((h, w), boxes, t), Mi, (TEX_W, TEX_H),
                                   flags=cv2.INTER_NEAREST) > 0
        stack.append(np.where(valid[..., None], warped.astype(np.float32), np.nan))
        clean.append(np.where((valid & keep)[..., None], warped.astype(np.float32), np.nan))
        seen.append(valid)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_all = np.nanmedian(np.stack(stack), axis=0)
            med = np.nanmedian(np.stack(clean), axis=0)
    med = np.where(np.isfinite(med), med, med_all)
    cover = np.mean(seen, axis=0)
    tex = _darken(np.nan_to_num(med, nan=0.0).astype(np.uint8))
    alpha = (np.clip(cover * 3.0, 0, 1) * _edge_alpha()).astype(np.float32)
    return tex, alpha


def court_segments() -> list[tuple[np.ndarray, np.ndarray, str]]:
    """World line segments (a, b, kind) with kind in {line, attack, centre, grid}."""
    L, W = COURT_LENGTH, COURT_WIDTH
    segs: list[tuple[np.ndarray, np.ndarray, str]] = []

    def s(a, b, k):
        segs.append((np.array([*a, 0.0]), np.array([*b, 0.0]), k))

    for x in np.arange(-2.0, L + 2.01, 1.0):
        s((x, -2.0), (x, W + 2.0), "grid")
    for y in np.arange(-2.0, W + 2.01, 1.0):
        s((-2.0, y), (L + 2.0, y), "grid")
    s((0, 0), (L, 0), "line")
    s((0, W), (L, W), "line")
    s((0, 0), (0, W), "line")
    s((L, 0), (L, W), "line")
    s((NET_X, 0), (NET_X, W), "centre")
    for x in ATTACK_LINE_X:
        s((x, 0), (x, W), "attack")
    return segs


def floor_circle(centre: np.ndarray, r: float, n: int = 48) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=True)
    return np.c_[centre[0] + r * np.cos(a), centre[1] + r * np.sin(a), np.zeros(n)]


def floor_ellipse(centre: np.ndarray, rx: float, ry: float, n: int = 64) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=True)
    return np.c_[centre[0] + rx * np.cos(a), centre[1] + ry * np.sin(a), np.zeros(n)]


def floor_arrow(a: np.ndarray, b: np.ndarray, head: float = 0.35) -> list[np.ndarray]:
    """Polylines (world, z=0) of an arrow a->b on the floor; empty if too short."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    d = b - a
    n = np.linalg.norm(d)
    if n < 0.15:
        return []
    u = d / n
    p = np.array([-u[1], u[0]])
    h = min(head, 0.45 * n)
    tip_l = b - h * u + 0.6 * h * p
    tip_r = b - h * u - 0.6 * h * p
    z = lambda q: np.c_[q, np.zeros(len(q))]  # noqa: E731
    return [z(np.array([a, b - 0.2 * h * u])), z(np.array([tip_l, b, tip_r]))]
