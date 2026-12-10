"""Ghost-digger video: per-frame rendering of a :class:`ClipScene`, title / legend cards,
and H.264 (imageio-ffmpeg) or OpenCV ``mp4v`` encoding."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

from vbghost.geometry.court import apply_h
from vbghost.viz import video_draw as vd
from vbghost.viz.video_geom import floor_ellipse, local_scale, offset_scale
from vbghost.viz.video_scene import DIGGERS, TRACK_T0, TRACK_T1, ClipScene
from vbghost.viz.video_seg import blend_mask, place_mask

log = logging.getLogger(__name__)
FPS = 10
BAR_H = 80  # caption strip below the broadcast frame
FREEZE_FRAMES = 10  # ~1 s at contact
DISCLAIMER = "model-based ghost — not a validated improvement"
HINDSIGHT_DISCLAIMER = "hindsight ghost — where the nearest digger needed to be"
HINDSIGHT_TITLE = "Missed balls: how far off was the defence?"


def disclaimer(kind: str) -> str:
    return HINDSIGHT_DISCLAIMER if kind == "hindsight" else DISCLAIMER
GHOST_R_M = 0.4
GAP_LABEL = True  # in-frame "gap X m -> Y m" label at the landing (off: --no-gap-label)
SHIFT_ARROW_THICK = 2  # real -> ghost floor line; > 2 draws a bold arrow with a head (--arrow-thick)


def _shift_arrow(layer: np.ndarray, pa: np.ndarray, pg: np.ndarray, color) -> None:
    """Real -> ghost floor shift: plain line (default) or a bold arrow with arrowhead."""
    if SHIFT_ARROW_THICK <= 2:
        vd.poly(layer, np.array([pa, pg]), color, SHIFT_ARROW_THICK)
        return
    a, b = tuple(int(round(v)) for v in pa), tuple(int(round(v)) for v in pg)
    length = max(1.0, float(np.hypot(*(np.asarray(pg) - np.asarray(pa)))))
    tip = min(0.45, 18.0 / length)  # head ~18 px, never more than 45 % of the shaft
    cv2.arrowedLine(layer, a, b, vd.BLACK, SHIFT_ARROW_THICK + 3, cv2.LINE_AA, 0, tip)
    cv2.arrowedLine(layer, a, b, color, SHIFT_ARROW_THICK, cv2.LINE_AA, 0, tip)


def _ghost_alpha(sc: ClipScene, t: int) -> float:
    return 0.30 + 0.45 * float(offset_scale(min(t, sc.c), TRACK_T0, sc.c))


def _real_outline(img: np.ndarray, sc: ClipScene, j: int, t: int) -> np.ndarray:
    """Thin outline in the role hue around the real digger (tracked frames only)."""
    if not TRACK_T0 <= t <= TRACK_T1:
        return img
    canon, box = sc.masks[j][t - TRACK_T0], sc.boxes[j, t]
    if canon is None or not np.isfinite(box).all():
        return img
    m = place_mask(canon, box[2] - box[0], box[3] - box[1])
    k = DIGGERS[j]
    return blend_mask(img, m, (int(box[0]), int(box[1])), vd.ROLE[k], 0, vd.ROLE[k], 2, fill=False)


def _ghost_silhouette(img: np.ndarray, sc: ClipScene, j: int, t: int) -> np.ndarray:
    """Role-coloured silhouette at the ghost floor point, perspective-scaled by the local
    floor scale ratio. The lowest mask row (the feet) sits on ``apply_h(Hinv[t], g)``, not
    the bottom of the placed box (boxes often extend below the feet). After the last
    tracked frame the last mask is reused."""
    if not sc.ghost_moves[j]:
        return img
    k, tref = DIGGERS[j], min(max(t, TRACK_T0), TRACK_T1)
    canon = sc.masks[j][tref - TRACK_T0]
    box, a_ref, g = sc.boxes[j, tref], sc.actual[j, tref], sc.ghost[j, t]
    if canon is None or not (np.isfinite(box).all() and np.isfinite(a_ref).all()
                             and np.isfinite(g).all()):
        return img
    Hi = sc.Hinv[t]
    s = local_scale(Hi, g) / max(local_scale(Hi, a_ref), 1e-6)
    gp = apply_h(Hi, g)
    m = place_mask(canon, (box[2] - box[0]) * s, (box[3] - box[1]) * s)
    rows = np.flatnonzero(m.any(axis=1))
    if not len(rows):
        return img
    feet = m[rows[-1]].nonzero()[0]
    tl = (int(round(gp[0] - feet.mean())), int(round(gp[1] - rows[-1])))
    return blend_mask(img, m, tl, vd.ROLE[k], _ghost_alpha(sc, t), vd.lighter(vd.ROLE[k], 0.6),
                      2, inner_edge=vd.darker(vd.ROLE[k]))


def _floor_marks(img: np.ndarray, sc: ClipScene, t: int) -> np.ndarray:
    Hi, out = sc.Hinv[t], img
    for j, k in enumerate(DIGGERS):
        a, g = sc.actual[j, t], sc.ghost[j, t]
        if not sc.ghost_moves[j]:
            g = np.full(2, np.nan)  # ghost == actual: draw only the real ring
        if np.isfinite(g).all() and t >= TRACK_T0:
            out = vd.soft_fill(out, floor_ellipse(Hi, g, (0.45, 0.3)), vd.BLACK, 0.45)
            ell = floor_ellipse(Hi, g, GHOST_R_M)
            out = vd.overlay(out, lambda L, e=ell, c=vd.ROLE[k]: vd.poly(L, e, c, filled=True), 0.35)
        if np.isfinite(a).all():
            ring = floor_ellipse(Hi, a, 0.45)
            out = vd.overlay(out, lambda L, e=ring: vd.poly(L, e, vd.WHITE, 1, closed=True), 0.75)
            if np.isfinite(g).all() and np.hypot(*(g - a)) > 0.15:
                pa, pg = apply_h(Hi, a), apply_h(Hi, g)
                out = vd.overlay(out, lambda L, a=pa, b=pg, c=vd.ROLE[k]: _shift_arrow(L, a, b, c),
                                 0.9 if SHIFT_ARROW_THICK > 2 else 0.8)
    return out


def _arc_marks(img: np.ndarray, sc: ClipScene, t: int) -> np.ndarray:
    """From contact on: faint dashed predicted arc and a pulsing floor ellipse (1 sigma of
    the fitted landing point, world-axis aligned) labelled "estimated landing zone".
    ``sc.arc`` is None for fits of quality ``none``; those clips show only the real path."""
    cam = sc.cams[t] if sc.cams is not None else None
    if sc.arc is None or cam is None or t < sc.c:
        return img
    from vbghost.geometry.camera import project  # lazy: owned by another workstream
    uv = project(cam.P, sc.arc.world)
    out = vd.overlay(img, lambda L: vd.dashed(L, uv, vd.PRED, 2, 9, 9), 0.55)
    Hi, land = sc.Hinv[t], sc.arc.land
    pulse = 0.92 + 0.08 * np.sin(2 * np.pi * (t - sc.c) / 8.0)
    sx, sy = sc.arc.sigma
    zone = floor_ellipse(Hi, land, (sx * pulse, sy * pulse), n=72)
    out = vd.soft_fill(out, zone, vd.PRED, 0.22 + 0.08 * pulse)
    out = vd.overlay(out, lambda L: vd.dashed(L, np.vstack([zone, zone[:1]]), vd.PRED, 2, 8, 6), 0.8)
    if not np.isfinite(zone).all():
        return out
    anchor = np.array([zone[:, 0].mean(), zone[:, 1].max()])
    return _centred_label(out, "estimated landing zone", anchor - [0, 8], 14)


def _ball_path_in_frame(sc: ClipScene, t: int) -> np.ndarray:
    """Ball pixels of frames <= t re-expressed in frame t's image (camera pan / zoom
    compensation through the floor homographies: Hinv[t] @ H[s], exact for a rotating
    broadcast camera). Frames without a homography break the line (NaN)."""
    pts = np.full((t + 1, 2), np.nan)
    for s in range(t + 1):
        if np.isfinite(sc.ball[s]).all() and np.isfinite(sc.H[s]).all():
            pts[s] = apply_h(sc.Hinv[t] @ sc.H[s], sc.ball[s])
    return pts


def _landed(sc: ClipScene, t: int) -> bool:
    return sc.arrival is not None and t >= (sc.arr_idx if sc.arr_idx is not None else sc.c)


def _landing_marks(img: np.ndarray, sc: ClipScene, t: int, R: float) -> np.ndarray:
    """Hindsight clips: the observed floor landing is the star - an expanding pulse ring,
    a solid disc and the gap label (real digger -> landing, and after an R m shift)."""
    Hi, land = sc.Hinv[t], sc.arrival
    t0 = sc.arr_idx if sc.arr_idx is not None else sc.c
    ph = ((t - t0) % 8) / 8.0
    out = vd.soft_fill(img, floor_ellipse(Hi, land, 0.6), vd.BALL, 0.35)
    ring = floor_ellipse(Hi, land, 0.35 + 0.9 * ph, n=72)
    out = vd.overlay(out, lambda L: vd.poly(L, ring, vd.BALL_HEAD, 3, closed=True), 0.9 * (1 - ph) + 0.1)
    disc = floor_ellipse(Hi, land, 0.3)
    out = vd.overlay(out, lambda L: (vd.poly(L, disc, vd.BALL, filled=True),
                                     vd.poly(L, disc, vd.BLACK, 2, closed=True)), 0.95)
    if not GAP_LABEL:
        return out
    if sc.gap is None:
        return _centred_label(out, "ball landed here", apply_h(Hi, land), 18)
    g0, g1 = sc.gap
    text = f"gap {g0:.1f} m → {g1:.1f} m with a {R:.0f} m earlier shift"
    return _centred_label(out, text, apply_h(Hi, land), 18)


def _centred_label(img: np.ndarray, text: str, anchor: np.ndarray, size: int) -> np.ndarray:
    """``vd.label`` horizontally centred under ``anchor`` (survives the split-screen crop)."""
    return vd.label(img, text, np.asarray(anchor, float) - [vd.text_width(text, size, True) / 2 + 16, 0],
                    size)


def _ball_marks(img: np.ndarray, sc: ClipScene, t: int) -> np.ndarray:
    out = img
    if sc.kind == "hindsight" and _landed(sc, t):
        try:
            R = float(sc.radius)
        except ValueError:
            R = float("nan")
        out = _landing_marks(out, sc, t, R)
    elif sc.arrival is not None and sc.arr_idx is not None and t >= sc.arr_idx:
        ring = floor_ellipse(sc.Hinv[t], sc.arrival, 0.35)
        out = vd.overlay(out, lambda L: (vd.poly(L, ring, vd.BALL, filled=True),
                                         vd.poly(L, ring, vd.BLACK, 1, closed=True)), 0.8)
    path = _ball_path_in_frame(sc, t)
    out = vd.overlay(out, lambda L: vd.solid_path(L, path, vd.BALL, 3), 0.9)
    return vd.ball_glow(out, sc.ball[t])


def caption(sc: ClipScene, t: int, w: int, title: str) -> np.ndarray:
    bar = np.full((BAR_H, w, 3), 24, np.uint8)
    phase = "before contact" if t < sc.c else ("CONTACT" if t == sc.c else "after contact")
    move = (f"nearest digger shifted R = {sc.radius} m" if sc.kind == "hindsight"
            else f"ghost move limit R = {sc.radius} m")
    items = [(title, (16, 10), 20, vd.WHITE, True),
             (f"attack zone {sc.zone} · attack from the {sc.attack_from} · {move} · "
              f"frame {t - sc.c:+d} ({phase})", (16, 38), 15, (220, 220, 220), False),
             (disclaimer(sc.kind), (16, 59), 12, vd.GREY, False)]
    x = w - 330
    for k in DIGGERS:
        items.append((f"{k}", (x + 22, 12), 15, vd.ROLE[k], True))
        cv2.circle(bar, (x + 10, 22), 7, vd.ROLE[k], -1, cv2.LINE_AA)
        x += 50
    items.append(("ghost = filled, real = outline", (w - 330, 38), 13, (220, 220, 220), False))
    items.append(("ball path solid · amber floor disc = arrival / landing zone", (w - 330, 58), 11, vd.GREY, False))
    return vd.put_texts(bar, items)


MODES = ("ghost", "real")


def render_overlay(sc: ClipScene, t: int, mode: str = "ghost", *, inset: bool = True,
                   contact_pill: bool = True) -> np.ndarray:
    """Broadcast frame ``t`` with overlays. ``real``: ball highlight + real digger outlines;
    ``ghost``: everything (ghost silhouettes, floor marks, predicted outcome, inset)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    out = sc.images[t]
    if out is None:
        raise ValueError(f"frame {t} missing for vid {sc.vid} clip {sc.clip}")
    if mode == "ghost":
        out = _arc_marks(_floor_marks(out, sc, t), sc, t)
    for j in range(len(DIGGERS)):
        out = _real_outline(out, sc, j, t)
        if mode == "ghost":
            out = _ghost_silhouette(out, sc, j, t)
    out = _ball_marks(out, sc, t)
    if mode == "ghost" and inset:
        tt = min(max(t, TRACK_T0), TRACK_T1)
        a = [(k, sc.actual[j, tt]) for j, k in enumerate(DIGGERS)] if t >= TRACK_T0 else []
        g = [(k, sc.ghost[j, t]) for j, k in enumerate(DIGGERS)] if t >= TRACK_T0 else []
        iw, _ = vd.inset_size()
        out = vd.draw_inset(out, (out.shape[1] - iw - 12, 12), a, g, sc.attacker,
                            sc.arrival if sc.arr_idx is not None and t >= sc.arr_idx else None)
    if t == sc.c and contact_pill:
        out = vd.pill(out, "CONTACT", (out.shape[1] // 2 - 60, 14), 22, vd.WHITE, vd.ACCENT)
    return out


def render_frame(sc: ClipScene, t: int, title: str, mode: str = "ghost") -> np.ndarray:
    out = render_overlay(sc, t, mode)
    return np.vstack([out, caption(sc, t, out.shape[1], title)])


def clip_frames(sc: ClipScene, title: str, mode: str = "ghost") -> Iterator[np.ndarray]:
    """Rendered frames of one clip, with a ~1 s freeze at contact."""
    for t in sc.frames:
        f = render_frame(sc, t, title, mode)
        for _ in range(FREEZE_FRAMES if t == sc.c else 1):
            yield f


def card(size: tuple[int, int], lines: list[tuple[str, int, tuple, bool]]) -> np.ndarray:
    """Dark text card; ``lines`` = (text, px size, bgr, bold), centred vertically."""
    w, h = size
    img = np.full((h, w, 3), 20, np.uint8)
    total = sum(s + 16 for _, s, _, _ in lines)
    y, items = (h - total) // 2, []
    for text, s, col, bold in lines:
        items.append((text, ((w - vd.text_width(text, s, bold)) // 2, y), s, col, bold))
        y += s + 16
    return vd.put_texts(img, items)


def legend_card(size: tuple[int, int], radius: str, kind: str = "model") -> np.ndarray:
    if kind == "hindsight":
        return _hindsight_legend(size, radius)
    lines = [("Ghost diggers", 44, vd.WHITE, True),
             ("Where a value model says the three back-row diggers should have drifted", 22,
              (220, 220, 220), False),
             (f"before attack contact (each may move at most R = {radius} m).", 22, (220, 220, 220), False),
             ("Coloured silhouette + floor disc = ghost;  thin outline + white floor ring = real digger", 18,
              vd.GREY, False),
             ("Left / middle / right digger:  sky blue / green / pink", 18, vd.GREY, False),
             ("Glowing ring = ball; amber line = its path so far; amber floor disc = where it arrived", 18, vd.GREY, False),
             ("Dashed arc + shaded ellipse = predicted flight and estimated landing zone (fitted clips only)",
              18, vd.GREY, False),
             ("Inset: top view of the court (hollow = actual, filled = ghost, triangle = attacker)", 18,
              vd.GREY, False),
             (DISCLAIMER, 18, vd.hex_bgr("#F2B8BF"), True)]
    img = card(size, lines)
    x = size[0] // 2 - 120
    for k in DIGGERS:
        cv2.circle(img, (x, size[1] - 90), 14, vd.ROLE[k], -1, cv2.LINE_AA)
        x += 120
    return img


def _hindsight_legend(size: tuple[int, int], radius: str) -> np.ndarray:
    lines = [(HINDSIGHT_TITLE, 40, vd.WHITE, True),
             ("Attacks that were not dug: the ball hit the floor.", 22, (220, 220, 220), False),
             (f"The ghost shows where the digger nearest the landing point would have been "
              f"after moving R = {radius} m", 20, (220, 220, 220), False),
             ("towards it before contact; the other two diggers stay where they were.", 20,
              (220, 220, 220), False),
             ("Coloured silhouette + floor disc = ghost;  thin outline + white floor ring = real digger", 18,
              vd.GREY, False),
             ("Glowing ring = ball; amber line = its path; pulsing amber disc = observed floor landing", 18,
              vd.GREY, False),
             ("Label: gap from the nearest real digger to the landing, before and after the shift", 18,
              vd.GREY, False),
             (HINDSIGHT_DISCLAIMER, 18, vd.hex_bgr("#F2B8BF"), True)]
    img = card(size, lines)
    x = size[0] // 2 - 120
    for k in DIGGERS:
        cv2.circle(img, (x, size[1] - 70), 14, vd.ROLE[k], -1, cv2.LINE_AA)
        x += 120
    return img


class VideoWriter:
    """H.264 via imageio-ffmpeg when available, else OpenCV mp4v (logged)."""

    def __init__(self, path: Path, size: tuple[int, int], fps: int = FPS) -> None:
        self.path, self.size = Path(path), size
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio_ffmpeg
            self._gen = imageio_ffmpeg.write_frames(
                str(self.path), size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
                output_params=["-crf", "21", "-preset", "medium", "-movflags", "+faststart"],
                macro_block_size=8)
            self._gen.send(None)
            self._cv, self.codec = None, "H.264 (libx264, yuv420p)"
        except ImportError:
            self._gen = None
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not self._cv.isOpened():
                raise OSError(f"cannot open video writer for {self.path}")
            self.codec = "MPEG-4 Part 2 (OpenCV mp4v)"
            log.warning("imageio-ffmpeg missing: writing mp4v, which browsers may not play")

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            raise ValueError(f"frame {frame.shape[1]}x{frame.shape[0]} != writer {self.size}")
        if self._gen is not None:
            self._gen.send(np.ascontiguousarray(frame))
        else:
            self._cv.write(frame)

    def write_all(self, frames: Iterable[np.ndarray]) -> int:
        n = 0
        for f in frames:
            self.write(f)
            n += 1
        return n

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
        else:
            self._cv.release()


def save_gif(frames: list[np.ndarray], path: Path, width: int = 640, fps: int = FPS) -> Path:
    from PIL import Image
    if not frames:
        raise ValueError("no frames for GIF")
    h = int(round(frames[0].shape[0] * width / frames[0].shape[1]))
    ims = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA),
                                        cv2.COLOR_BGR2RGB)).quantize(colors=128, dither=Image.Dither.NONE)
           for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0,
                optimize=True)
    return path
