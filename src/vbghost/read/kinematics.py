"""Raw per-clip time series for the read model (attacker pose in pixels, ball, cameras).

Everything here is *per frame*; no aggregation over time happens in this module, so
causality is enforced in one place only (:mod:`vbghost.read.features`, which slices
frames ``<= c + k``). Image x is mirrored (sign flip) for attacks from the right so
that +x always points towards the defence; y points down in the image.

The attacker's pose track is recovered from ``derived/pose`` by matching the
box-normalised keypoints stored in ``sequences.npz`` (exact affine relation per frame),
so kinematics are in pixels (aspect ratio preserved) rather than box units.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vbghost.config import derived_dir
from vbghost.io.ball import load_ball

N_FRAMES = 41
SEQ_OFFSETS = np.arange(-10, 10)
CONF_MIN = 0.3
MATCH_MAX_RESID = 0.02  # box units; a correct track fits the stored keypoints exactly
KP = dict(nose=0, lear=3, rear=4, lsh=5, rsh=6, lel=7, rel=8, lwr=9, rwr=10,
          lhip=11, rhip=12, lank=15, rank=16)


@dataclass(frozen=True)
class ClipSeries:
    """Per-clip raw series. ``kp`` [41,17,2] mirrored pixels (NaN = missing/low conf),
    ``ball`` [41,2] raw pixels, ``H`` [41,3,3] image->floor (NaN where not ok),
    ``dig`` [3,20,2] canonical digger tracks on SEQ_OFFSETS, ``c`` contact index,
    ``mirror`` -1 for right attacks else +1."""
    kp: np.ndarray
    ball: np.ndarray
    H: np.ndarray
    dig: np.ndarray
    c: int
    mirror: float


def _fit_resid(raw: np.ndarray, norm: np.ndarray) -> float:
    """Mean residual of the best per-axis affine map raw -> norm over shared points."""
    ok = np.isfinite(raw).all(-1) & np.isfinite(norm).all(-1)
    if ok.sum() < 5:
        return np.inf
    res = []
    for ax in (0, 1):
        A = np.stack([raw[ok, ax], np.ones(ok.sum())], 1)
        coef, *_ = np.linalg.lstsq(A, norm[ok, ax], rcond=None)
        res.append(np.abs(A @ coef - norm[ok, ax]).mean())
    return float(np.mean(res))


def match_attacker(kpts: np.ndarray, att_norm: np.ndarray, c: int,
                   mirror: float) -> int | None:
    """Index of the pose track whose pixels map affinely onto ``att_norm`` [20,17,3]."""
    norm = att_norm[..., :2].astype(np.float64).copy()
    if mirror < 0:
        norm[..., 0] = 1.0 - norm[..., 0]
    best, best_r = None, np.inf
    for n in range(kpts.shape[0]):
        rs = []
        for s, off in enumerate(SEQ_OFFSETS):
            f = c + off
            if 0 <= f < N_FRAMES and np.isfinite(norm[s]).any():
                rs.append(_fit_resid(kpts[n, f, :, :2].astype(np.float64), norm[s]))
        r = np.nanmedian(rs) if rs else np.inf
        if r < best_r:
            best, best_r = n, r
    return best if best_r <= MATCH_MAX_RESID else None


def _attacker_px(pose: dict | None, att_norm: np.ndarray, c: int, mirror: float) -> np.ndarray:
    out = np.full((N_FRAMES, 17, 2), np.nan)
    if pose is None or not np.isfinite(att_norm[..., 0]).any():
        return out
    n = match_attacker(pose["kpts"], att_norm, c, mirror)
    if n is None:
        return out
    k = pose["kpts"][n].astype(np.float64)
    xy = np.where((k[..., 2] >= CONF_MIN)[..., None], k[..., :2], np.nan)
    xy[..., 0] *= mirror
    return xy


def _load_npz(path) -> dict | None:
    if not path.exists():
        return None
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _court_H(vid: int, clip: int) -> np.ndarray:
    z = _load_npz(derived_dir() / "court" / str(vid) / f"{clip}.npz")
    H = np.full((N_FRAMES, 3, 3), np.nan)
    if z is None:
        return H
    ok = np.asarray(z["ok"], bool) & np.isfinite(z["H"]).all(axis=(1, 2))
    H[ok] = z["H"][ok]
    return H


def _one_series(r: pd.Series, att_norm: np.ndarray, dig: np.ndarray) -> ClipSeries:
    vid, clip, c = int(r["vid"]), int(r["clip"]), int(r["c"])
    mirror = -1.0 if r["attack_from"] == "right" else 1.0
    pose = _load_npz(derived_dir() / "pose" / str(vid) / f"{clip}.npz")
    try:
        ball = load_ball(vid, clip)
    except (FileNotFoundError, ValueError):
        ball = np.full((N_FRAMES, 2), np.nan)
    return ClipSeries(kp=_attacker_px(pose, att_norm, c, mirror),
                      ball=np.asarray(ball, np.float64), H=_court_H(vid, clip),
                      dig=np.asarray(dig, np.float64), c=c, mirror=mirror)


def load_series(samples: pd.DataFrame, seqs: dict,
                threads: int = 12) -> dict[tuple[int, int], ClipSeries]:
    """Build :class:`ClipSeries` for every row of ``samples`` (index = samples position
    used by ``seqs['row']``). File reads are I/O bound, so they run on threads."""
    row_to_seq = {int(r): i for i, r in enumerate(seqs["row"])}
    jobs = []
    for pos, r in samples.iterrows():
        si = row_to_seq.get(int(pos))
        att = seqs["att_kpts"][si] if si is not None else np.full((20, 17, 3), np.nan)
        dig = seqs["dig_dw"][si] if si is not None else np.full((3, 20, 2), np.nan)
        jobs.append(((int(r["vid"]), int(r["clip"])), r, att, dig))
    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(lambda j: _one_series(j[1], j[2], j[3]), jobs))
    return {j[0]: s for j, s in zip(jobs, res)}


def save_cache(series: dict, path) -> None:
    keys = list(series)
    np.savez_compressed(path, keys=np.array(keys), **{
        f: np.stack([getattr(series[k], f) for k in keys]) for f in ("kp", "ball", "H", "dig")},
        c=np.array([series[k].c for k in keys]), mirror=np.array([series[k].mirror for k in keys]))


def load_cache(path) -> dict[tuple[int, int], ClipSeries]:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    return {(int(k[0]), int(k[1])): ClipSeries(kp=d["kp"][i], ball=d["ball"][i], H=d["H"][i],
                                               dig=d["dig"][i], c=int(d["c"][i]),
                                               mirror=float(d["mirror"][i]))
            for i, k in enumerate(d["keys"])}


def stabilise_upto(ball: np.ndarray, H: np.ndarray, ref: int, max_shift: float = 250.0) -> np.ndarray:
    """Ball frames ``0..ref`` mapped into the image of frame ``ref`` (camera motion
    removed, as :func:`vbghost.features.arrival_motion.stabilize_ball`), using only
    homographies of frames ``<= ref``; later frames are NaN. Vectorised."""
    b = np.full_like(ball, np.nan)
    if not 0 <= ref < len(ball):
        return b
    b[: ref + 1] = ball[: ref + 1]
    if not np.isfinite(H[ref]).all():
        return b
    inv_ref = np.linalg.inv(H[ref])
    M = np.einsum("ij,fjk->fik", inv_ref, H[: ref + 1])
    p = np.concatenate([b[: ref + 1], np.ones((ref + 1, 1))], 1)
    q = np.einsum("fij,fj->fi", M, p)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = q[:, :2] / q[:, 2:3]
    ok = np.isfinite(q).all(1) & (np.linalg.norm(q - b[: ref + 1], axis=1) <= max_shift)
    b[: ref + 1][ok] = q[ok]
    return b


def joint(kp: np.ndarray, name: str) -> np.ndarray:
    return kp[..., KP[name], :]


def mid(kp: np.ndarray, a: str, b: str) -> np.ndarray:
    return 0.5 * (joint(kp, a) + joint(kp, b))
