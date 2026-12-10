"""Per-clip data for the ghost-digger video: frames, smoothed homographies, digger floor
tracks, ghost tracks, silhouettes, ball and (optional) fitted 3-D ball arc."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vbghost import config
from vbghost.geometry.court import apply_h, canonical_to_world
from vbghost.geometry.homography import smooth_homographies
from vbghost.io.ball import load_ball
from vbghost.io.tracks import load_tracks
from vbghost.viz.video_geom import ghost_track, smooth_track
from vbghost.viz.video_seg import segment_box, stabilise

log = logging.getLogger(__name__)
DIGGERS = ("L", "M", "R")
TRACK_T0, TRACK_T1 = 10, 29  # tracked frame indices (inclusive)
STILL_GHOST_M = 0.05  # a ghost this close to the actual digger is not drawn
ARC_QUALITIES = ("good", "approx")  # arrival3d fits trusted enough to draw
SIGMA_MIN, SIGMA_MAX = 0.5, 4.0  # landing-zone 1-sigma clamp (m)


def _clamp_sigma(v) -> float:
    """Landing sigma clamped to [SIGMA_MIN, SIGMA_MAX]; missing / non-finite -> SIGMA_MAX."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return SIGMA_MAX
    return float(np.clip(f, SIGMA_MIN, SIGMA_MAX)) if np.isfinite(f) else SIGMA_MAX


@dataclass(frozen=True)
class Arc:
    world: np.ndarray  # [K, 3] predicted ball positions from contact to the floor
    land: np.ndarray  # (X, Y) floor landing point
    first_touch: np.ndarray | None  # (X, Y) at dig height, if known
    sigma: tuple[float, float] = (SIGMA_MAX, SIGMA_MAX)  # (sigma_d, sigma_w) m, clamped


@dataclass(frozen=True)
class ClipScene:
    vid: int
    clip: int
    attack_from: str
    zone: str
    radius: str
    c: int
    arr_idx: int | None
    frames: tuple[int, ...]  # indices rendered (homography ok)
    images: tuple[np.ndarray | None, ...]  # BGR per index 0..40
    H: np.ndarray  # [41,3,3] smoothed image -> world
    Hinv: np.ndarray  # [41,3,3] world -> image
    actual: np.ndarray  # [3,41,2] world digger floor points (NaN untracked)
    ghost: np.ndarray  # [3,41,2] world ghost floor points
    boxes: np.ndarray  # [3,41,4] image boxes (NaN untracked)
    masks: tuple[tuple[np.ndarray | None, ...], ...]  # [3][t - TRACK_T0] canonical masks
    ball: np.ndarray  # [41,2] image px
    arrival: np.ndarray | None  # (X, Y)
    attacker: np.ndarray | None  # (X, Y)
    arc: Arc | None
    cams: tuple | None  # per-frame Camera or None (only when arc is present)
    kind: str = "model"  # ghost_kind: "model" (value-model ghost) or "hindsight"
    ghost_moves: tuple[bool, ...] = (True, True, True)  # per digger: ghost != actual
    gap: tuple[float, float] | None = None  # hindsight: (gap_actual, gap_after_R) m


def _court(vid: int, clip: int) -> tuple[np.ndarray, np.ndarray]:
    path = config.derived_dir() / "court" / str(vid) / f"{clip}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"no homography file {path}")
    with np.load(path) as z:
        H, ok = np.array(z["H"]), np.array(z["ok"], bool)
    ok = ok & np.isfinite(H).reshape(len(H), -1).all(axis=1)
    if H.shape != (config.N_FRAMES, 3, 3) or not ok.any():
        raise ValueError(f"{path}: unusable homographies (shape {H.shape}, {ok.sum()} ok)")
    return H, ok


def _pose(vid: int, clip: int) -> tuple[np.ndarray, np.ndarray] | None:
    path = config.derived_dir() / "pose" / str(vid) / f"{clip}.npz"
    if not path.is_file():
        return None
    with np.load(path) as z:
        return np.array(z["kpts"], float), np.array(z["track_ids"])


def _world_pt(row: pd.Series, d: str, w: str, side: str) -> np.ndarray | None:
    if pd.isna(row.get(d)) or pd.isna(row.get(w)):
        return None
    return canonical_to_world(np.array([row[d], row[w]], float), side)


def _digger_tracks(row, sample, H, images, r: str):
    """Smoothed world feet tracks, ghost tracks, boxes and silhouette masks of L/M/R."""
    tr = load_tracks(int(row["vid"]), int(row["clip"]))
    pose = _pose(int(row["vid"]), int(row["clip"]))
    T = config.N_FRAMES
    actual, ghost = np.full((3, T, 2), np.nan), np.full((3, T, 2), np.nan)
    boxes = np.full((3, T, 4), np.nan)
    masks: list[tuple] = []
    c = int(sample["c"])
    for j, k in enumerate(DIGGERS):
        tid = sample.get(f"dig{k}_tid")
        hit = np.flatnonzero(tr.track_ids == tid) if pd.notna(tid) else []
        if len(hit) == 0:
            log.warning("vid %s clip %s: no track for digger %s", row["vid"], row["clip"], k)
            masks.append((None,) * (TRACK_T1 - TRACK_T0 + 1))
            continue
        b = tr.boxes[hit[0]]
        boxes[j] = b
        feet = np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], -1)
        raw = np.array([apply_h(H[t], feet[t]) if np.isfinite(feet[t]).all() else [np.nan] * 2
                        for t in range(T)])
        actual[j] = smooth_track(raw, sigma=1.0)
        a_c = _world_pt(row, f"dig{k}_d", f"dig{k}_w", row["attack_from"])
        g_c = _world_pt(row, f"dig{k}_d_ghost_{r}", f"dig{k}_w_ghost_{r}", row["attack_from"])
        if a_c is not None and g_c is not None:
            base = actual[j].copy()
            if not np.isfinite(base[c]).all():
                base[c] = a_c
            ghost[j] = ghost_track(base, g_c - a_c, TRACK_T0, c)
        kp = None
        if pose is not None:
            ph = np.flatnonzero(pose[1] == tid)
            kp = pose[0][ph[0]] if len(ph) else None
        seg = [segment_box(images[t], b[t], None if kp is None else kp[t])
               if images[t] is not None and TRACK_T0 <= t <= TRACK_T1 else None for t in range(T)]
        lo = [m for m in seg if m is not None]
        log.info("vid %s clip %s digger %s: %d/%d masks ok", row["vid"], row["clip"], k, len(lo),
                 TRACK_T1 - TRACK_T0 + 1)
        masks.append(tuple(stabilise(seg[TRACK_T0:TRACK_T1 + 1])))
    return actual, ghost, boxes, tuple(masks)


def load_arc(arc_row: pd.Series | None, fps_default: float = 25.0) -> Arc | None:
    """Fitted ballistic arc from an arrival3d.parquet row; None if missing / incomplete or
    its ``quality`` is not good / approx. Canonical axes are +-1x world axes, so sigma_d
    is the world-X and sigma_w the world-Y semi-axis of the landing zone."""
    if arc_row is None or str(arc_row.get("quality", "none")) not in ARC_QUALITIES:
        return None
    need = ["contact_X", "contact_Y", "contact_Z", "v0_X", "v0_Y", "v0_Z", "land0_X", "land0_Y"]
    if any(pd.isna(arc_row.get(n)) for n in need):
        return None
    from vbghost.features.ball3d import simulate  # lazy: module owned by another workstream
    p0 = np.array([arc_row[n] for n in need[:3]], float)
    v0 = np.array([arc_row[n] for n in need[3:6]], float)
    ts = np.arange(0.0, 3.0, 0.5 / float(arc_row.get("fps", fps_default) or fps_default))
    pos = np.asarray(simulate(p0, v0, ts))
    below = np.flatnonzero(pos[:, 2] <= 0)
    pos = pos[: below[0] + 1] if len(below) else pos
    land = np.array([arc_row["land0_X"], arc_row["land0_Y"]], float)
    pos = np.vstack([pos[:-1], [*land, 0.0]]) if len(below) else pos
    dig = None
    if pd.notna(arc_row.get("land_dig_X")) and pd.notna(arc_row.get("land_dig_Y")):
        dig = np.array([arc_row["land_dig_X"], arc_row["land_dig_Y"]], float)
    sigma = (_clamp_sigma(arc_row.get("sigma_d")), _clamp_sigma(arc_row.get("sigma_w")))
    return Arc(pos, land, dig, sigma)


def _ghost_moves(row: pd.Series, r: str) -> tuple[bool, ...]:
    """Per digger: does the ghost differ from the actual position by > STILL_GHOST_M?"""
    out = []
    for k in DIGGERS:
        v = [row.get(n) for n in (f"dig{k}_d", f"dig{k}_w", f"dig{k}_d_ghost_{r}",
                                  f"dig{k}_w_ghost_{r}")]
        out.append(not any(pd.isna(x) for x in v)
                   and float(np.hypot(v[2] - v[0], v[3] - v[1])) > STILL_GHOST_M)
    return tuple(out)


def _gap(row: pd.Series, r: str) -> tuple[float, float] | None:
    a, b = row.get("gap_actual"), row.get(f"gap_after_{r}")
    return None if a is None or b is None or pd.isna(a) or pd.isna(b) else (float(a), float(b))


def build_scene(row: pd.Series, sample: pd.Series, radius: str, raw_root: Path,
                arc_row: pd.Series | None = None) -> ClipScene:
    vid, clip = int(row["vid"]), int(row["clip"])
    H_raw, ok = _court(vid, clip)
    H = smooth_homographies(H_raw, ok, sigma=2.0)
    Hinv = np.array([np.linalg.inv(h) if np.isfinite(h).all() else np.full((3, 3), np.nan)
                     for h in H])
    images = []
    for t in range(config.N_FRAMES):
        p = raw_root / str(vid) / str(clip) / f"{config.frame_id(clip, t)}.jpg"
        images.append(cv2.imread(str(p), cv2.IMREAD_COLOR) if p.is_file() else None)
    frames = tuple(t for t in range(config.N_FRAMES) if ok[t] and images[t] is not None
                   and np.isfinite(Hinv[t]).all())
    if not frames:
        raise ValueError(f"vid {vid} clip {clip}: no renderable frames")
    actual, ghost, boxes, masks = _digger_tracks(row, sample, H, images, radius)
    kind = str(row.get("ghost_kind", "model") or "model")
    # hindsight clips use the observed floor landing; the 3-D fit estimate is not drawn
    arc, cams = (None if kind == "hindsight" else load_arc(arc_row)), None
    if arc is not None:
        from vbghost.geometry.camera import clip_cameras  # lazy: owned by another workstream
        h, w = next(im for im in images if im is not None).shape[:2]
        cams = tuple(clip_cameras(H, ok, float(w), float(h))[0])
    arr_idx = sample.get("arr_idx")
    return ClipScene(
        vid=vid, clip=clip, attack_from=str(row["attack_from"]), zone=str(row.get("zone", "?")),
        radius=radius, c=int(sample["c"]),
        arr_idx=int(arr_idx) if pd.notna(arr_idx) else None, frames=frames,
        images=tuple(images), H=H, Hinv=Hinv, actual=actual, ghost=ghost, boxes=boxes,
        masks=masks, ball=load_ball(vid, clip),
        arrival=_world_pt(row, "arr_d", "arr_w", row["attack_from"]),
        attacker=_world_pt(row, "att_d", "att_w", row["attack_from"]), arc=arc, cams=cams,
        kind=kind, ghost_moves=_ghost_moves(row, radius),
        gap=_gap(row, radius))
