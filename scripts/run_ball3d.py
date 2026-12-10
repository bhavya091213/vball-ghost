"""3D ballistic arrival for every spike clip with a court fit.

Pass 1 estimates the frame rate per video from free-flight set arcs (frames c-12..c-1).
Pass 2 fits the spike (frames c+1 .. frame before the first post-contact touch /
deflection found by ``vbghost.features.arrival`` = ``arr_idx`` in samples.parquet) and
also refits with only the first K = 3..6 observed frames.

Output: ``derived/arrival3d.parquet`` (schema in the module ``COLUMNS`` docstring of
``row_from_fit``). Usage: ``python scripts/run_ball3d.py [--workers 10] [--limit N]``.
"""

from __future__ import annotations

import argparse
import logging
from types import SimpleNamespace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from vbghost.config import derived_dir
from vbghost.features.arrival_motion import block_deflects, stabilize_ball
from vbghost.features.ball3d import DIG_Z, fit_ballistic, fit_set_fps, simulate
from vbghost.geometry.camera import clip_cameras
from vbghost.geometry.court import canonical_to_world, world_to_canonical
from vbghost.io.ball import load_ball

log = logging.getLogger("run_ball3d")
SET_WINDOW = 12
EARLY_K = (3, 4, 5, 6)
MAX_OBS = 16
D_OK, W_OK = (-1.0, 11.0), (-2.0, 11.0)


def load_clip(vid: int, clip: int, img_w: float, img_h: float):
    z = np.load(derived_dir() / "court" / str(vid) / f"{clip}.npz")
    cams, raw = clip_cameras(z["H"], z["ok"].astype(bool), img_w, img_h)
    return cams, raw, load_ball(vid, clip)


def _obs(cams, ball, idx):
    keep = [i for i in idx if 0 <= i < len(ball) and cams[i] is not None
            and np.isfinite(ball[i]).all()]
    return keep, [cams[i] for i in keep], ball[keep]


def _prior(row) -> np.ndarray | None:
    if not (np.isfinite(row.att_d) and np.isfinite(row.att_w)):
        return None
    return canonical_to_world(np.array([row.att_d, row.att_w]), row.attack_from)


def set_fps_task(row) -> dict:
    out = {"vid": row.vid, "clip": row.clip, "set_fps": np.nan, "set_rmse": np.nan,
           "set_fps_sd": np.nan, "set_n": 0}
    try:
        cams, _, ball = load_clip(row.vid, row.clip, row.img_w, row.img_h)
        keep, cs, uv = _obs(cams, ball, range(int(row.c) - SET_WINDOW, int(row.c)))
        if len(keep) < 8:
            return out
        fps, rmse, sd = fit_set_fps(cs, uv, np.array(keep), _prior(row))
        out.update(set_fps=fps, set_rmse=rmse, set_fps_sd=sd, set_n=len(keep))
    except (ValueError, FileNotFoundError, np.linalg.LinAlgError) as exc:
        log.debug("set fps %s/%s: %s", row.vid, row.clip, exc)
    return out


def _end_index(row, ball, cams) -> tuple[int, bool]:
    """Last free-flight frame and whether a block deflected the ball."""
    c = int(row.c)
    end = int(row.arr_idx) - 1 if np.isfinite(row.arr_idx) else len(ball) - 1
    blocked = bool(row.arr_block_touch) if row.arr_block_touch is not None else False
    if not blocked:  # independent check on the camera-stabilised track
        Hs = np.stack([np.linalg.inv(cm.P[:, [0, 1, 3]]) if cm is not None
                       else np.full((3, 3), np.nan) for cm in cams])
        stab = stabilize_ball(ball, Hs, c)
        for i in range(c + 2, min(end, c + 6) + 1):
            if block_deflects(stab, c, i):
                end, blocked = i, True
                break
    return min(end, c + MAX_OBS), blocked


def _quality(res, n_obs, blocked, contact_at_bound, land_dw) -> tuple[str, list[str]]:
    flags = []
    if n_obs < 4:
        flags.append("few_frames")
    if res.cond > 1e6 or not np.isfinite(res.sigma_land).all():
        flags.append("ill_conditioned")
    if blocked:
        flags.append("block_deflected")
    if contact_at_bound:
        flags.append("contact_at_bound")
    if not np.isfinite(land_dw).all():
        flags.append("no_landing")
    elif not (D_OK[0] <= land_dw[0] <= D_OK[1] and W_OK[0] <= land_dw[1] <= W_OK[1]):
        flags.append("out_of_court")
    sig = float(np.max(res.sigma_land)) if np.isfinite(res.sigma_land).all() else np.inf
    if res.rmse_px > 6:
        flags.append("high_rmse")
    hard = {"no_landing", "out_of_court", "few_frames"}
    if hard & set(flags) or sig > 3.0 or res.rmse_px > 10:
        return "none", flags
    if flags or sig > 1.0 or res.rmse_px > 4 or n_obs < 5:
        return "approx", flags
    return "good", flags


def fit_task(args) -> dict:
    row, fps = args
    base = {"vid": row.vid, "clip": row.clip, "fps": fps, "quality": "none",
            "flags": "", "n_obs": 0}
    try:
        cams, raw, ball = load_clip(row.vid, row.clip, row.img_w, row.img_h)
        c = int(row.c)
        end, blocked = _end_index(row, ball, cams)
        keep, cs, uv = _obs(cams, ball, range(c + 1, end + 1))
        base.update(n_obs=len(keep), focal=float(np.nanmedian(raw)) if np.isfinite(raw).any() else np.nan,
                    focal_c=cams[c].focal if cams[c] is not None else np.nan)
        if len(keep) < 3:
            base["flags"] = "few_frames" + (";blocker_touch" if row.arr_track_role == "blocker" else "")
            return base
        fr = np.array(keep) - c
        prior = _prior(row)
        res = fit_ballistic(cs, uv, fr, fps, row.attack_from, prior)
        base.update(_fit_columns(res, row, fps, blocked))
        for K in EARLY_K:
            if len(keep) >= K:
                rk = fit_ballistic(cs[:K], uv[:K], fr[:K], fps, row.attack_from, prior)
                base[f"k{K}_land0_X"], base[f"k{K}_land0_Y"] = rk.land0
                base[f"k{K}_dig_X"], base[f"k{K}_dig_Y"] = rk.land_dig
                if np.isfinite(row.arr_idx):
                    t = (row.arr_idx - c) / fps
                    base[f"k{K}_touch_X"], base[f"k{K}_touch_Y"], base[f"k{K}_touch_Z"] = \
                        simulate(rk.p0, rk.v0, np.array([t]))[0]
    except (ValueError, FileNotFoundError, np.linalg.LinAlgError) as exc:
        base["flags"] = f"error:{exc}"[:120]
    return base


def _fit_columns(res, row, fps, blocked) -> dict:
    from vbghost.features.ball3d import CONTACT_Z
    side = row.attack_from
    dw = world_to_canonical(res.land_dig, side) if np.isfinite(res.land_dig).all() \
        else np.full(2, np.nan)
    at_bound = bool(min(res.p0[2] - CONTACT_Z[0], CONTACT_Z[1] - res.p0[2]) < 0.02)
    quality, flags = _quality(res, res.n_obs, blocked, at_bound, dw)
    out = {
        "contact_X": res.p0[0], "contact_Y": res.p0[1], "contact_Z": res.p0[2],
        "v0_X": res.v0[0], "v0_Y": res.v0[1], "v0_Z": res.v0[2],
        "speed": float(np.linalg.norm(res.v0)),
        "land0_X": res.land0[0], "land0_Y": res.land0[1],
        "land_dig_X": res.land_dig[0], "land_dig_Y": res.land_dig[1],
        "arr3d_d": dw[0], "arr3d_w": dw[1],
        "tof_frames": res.tof_dig * fps, "tof0_frames": res.tof0 * fps,
        "rmse_px": res.rmse_px, "cond": res.cond,
        # sigma in X/Y -> canonical (axis-aligned, so only a relabel)
        "sigma_d": res.sigma_land[0], "sigma_w": res.sigma_land[1],
        "sigma_X": res.sigma_land[0], "sigma_Y": res.sigma_land[1],
        "quality": quality, "flags": ";".join(flags), "dig_z": DIG_Z,
    }
    if np.isfinite(row.arr_idx):
        t = (row.arr_idx - int(row.c)) / fps
        out["touch_X"], out["touch_Y"], out["touch_Z"] = \
            simulate(res.p0, res.v0, np.array([t]))[0]
    return out


def video_fps(sets: pd.DataFrame, default: float) -> dict[int, float]:
    """Per-video fps: median of trustworthy set fits snapped to 25 or 30 when the
    evidence is clear, else the global snapped median."""
    good = sets[(sets.set_rmse < 3) & (sets.set_fps > 16) & (sets.set_fps < 44)]
    glob = float(good.set_fps.median()) if len(good) else default
    snap = lambda f: 25.0 if abs(f - 25) <= abs(f - 30) else 30.0  # noqa: E731
    out = {}
    for vid in sets.vid.unique():
        g = good[good.vid == vid].set_fps
        out[int(vid)] = snap(float(g.median())) if len(g) >= 5 else snap(glob)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fps", type=float, default=0.0, help="force one fps (skip pass 1)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = pd.read_parquet(derived_dir() / "samples.parquet")
    s = s[s.court_ok.fillna(False).astype(bool) & s.c.notna()].reset_index(drop=True)
    if a.limit:
        s = s.sample(n=min(a.limit, len(s)), random_state=0).reset_index(drop=True)
    keep_cols = ["vid", "clip", "c", "img_w", "img_h", "attack_from", "att_d", "att_w",
                 "arr_idx", "arr_block_touch", "arr_track_role"]
    rows = [SimpleNamespace(**{k: (None if pd.isna(v) and k == "arr_block_touch" else v)
                               for k, v in r.items()})
            for r in s[keep_cols].astype(object).to_dict("records")]
    with Pool(a.workers) as pool:
        if a.fps > 0:
            fps_map = {int(v): a.fps for v in s.vid.unique()}
        else:
            sets = pd.DataFrame(pool.map(set_fps_task, rows, chunksize=8))
            sets.to_parquet(derived_dir() / "ball3d_set_fps.parquet")
            fps_map = video_fps(sets, 25.0)
            ok = sets[sets.set_rmse < 3].set_fps
            log.info("set-arc fps: n=%d median=%.2f IQR=%.2f-%.2f", len(ok), ok.median(),
                     ok.quantile(.25), ok.quantile(.75))
        res = pool.map(fit_task, [(r, fps_map[int(r.vid)]) for r in rows], chunksize=4)
    out = pd.DataFrame(res)
    out["quality"] = pd.Categorical(out.quality, categories=["good", "approx", "none"])
    path = derived_dir() / ("arrival3d.parquet" if not a.limit else "arrival3d_sample.parquet")
    out.to_parquet(path)
    log.info("wrote %s rows=%d quality=%s", path, len(out), out.quality.value_counts().to_dict())


if __name__ == "__main__":
    main()
