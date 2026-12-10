"""Validation of the 3D ballistic arrival (``derived/arrival3d.parquet``).

    python scripts/eval_ball3d.py synth [--n 400]   # (a) synthetic cameras + noise
    python scripts/eval_ball3d.py real              # (b)-(d) + comparison to arr_d/arr_w
    python scripts/eval_ball3d.py audit [--n 8]     # diagnostic images -> derived/ball3d_audit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from vbghost.config import derived_dir
from vbghost.features.ball3d import DIG_Z, crossing, fit_ballistic, simulate
from vbghost.geometry.camera import Camera, camera_from_homography, intrinsics, project
from vbghost.geometry.court import canonical_to_world, world_to_canonical

FPS = 25.0


def _look_at(center, target, f) -> Camera:
    c = np.asarray(center, float)
    z = (np.asarray(target, float) - c) / np.linalg.norm(np.asarray(target, float) - c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return Camera(K=intrinsics(f, 640, 360), R=R, t=-R @ c)


def _aim(p0, target, hspeed, k) -> np.ndarray | None:
    """v0 with horizontal speed ``hspeed`` towards ``target`` (X, Y) reaching it at
    dig height (bisection on the vertical launch speed)."""
    dxy = target - p0[:2]
    u = dxy / np.linalg.norm(dxy)
    lo, hi = -20.0, 8.0
    for _ in range(50):
        vz = 0.5 * (lo + hi)
        land, _ = crossing(p0, np.r_[u * hspeed, vz], DIG_Z, k, dt=0.002)
        if not np.isfinite(land).all():
            return None
        if np.linalg.norm(land - p0[:2]) > np.linalg.norm(dxy):
            hi = vz
        else:
            lo = vz
    return np.r_[u * hspeed, 0.5 * (lo + hi)]


def synth(n: int, noise: float, focal_err: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n:
        f = float(np.exp(rng.uniform(np.log(1500), np.log(3000))))
        cam = _look_at([rng.normal(9, 3), rng.normal(-23, 3), rng.normal(10, 2)],
                       [rng.normal(9, 2), 4.5, 1.0], f)
        p0 = np.array([rng.uniform(7.0, 8.8), rng.uniform(0.5, 8.5), rng.uniform(2.6, 3.4)])
        target = np.array([9 + rng.uniform(1.0, 8.5), rng.uniform(0.5, 8.5)])
        v0 = _aim(p0, target, rng.uniform(12, 25), 0.035)
        if v0 is None:
            continue
        land_true, tof = crossing(p0, v0, DIG_Z)
        G = cam.K @ np.column_stack([cam.R[:, 0], cam.R[:, 1], cam.t])
        fit_cam = camera_from_homography(np.linalg.inv(G), f * (1 + rng.normal(0, focal_err)),
                                         640, 360) if focal_err > 0 else cam
        for K in (4, 6, 8):
            fr = np.arange(1, K + 1)
            if fr[-1] / FPS > tof:
                continue
            uv = project(cam.P, simulate(p0, v0, fr / FPS)) + rng.normal(0, noise, (K, 2))
            prior = p0[:2] + rng.normal(0, 0.7, 2)
            try:
                r = fit_ballistic([fit_cam] * K, uv, fr, FPS, "left", prior)
            except ValueError:
                continue
            err = r.land_dig - land_true
            rows.append({"K": K, "noise": noise, "focal_err": focal_err, "errX": err[0],
                         "errY": err[1], "err": float(np.hypot(*err)),
                         "z_err": r.p0[2] - p0[2], "sigX": r.sigma_land[0],
                         "sigY": r.sigma_land[1], "rmse": r.rmse_px})
    return pd.DataFrame(rows)


def _q(x: pd.Series) -> str:
    x = x.dropna()
    if len(x) == 0:
        return "n=0"
    q = x.quantile([0.25, 0.5, 0.75, 0.9])
    return f"n={len(x)} med={q[0.5]:.2f} IQR={q[0.25]:.2f}-{q[0.75]:.2f} p90={q[0.9]:.2f}"


def run_synth(n: int) -> None:
    for noise, fe in ((1.0, 0.0), (2.0, 0.0), (1.5, 0.1)):
        d = synth(n, noise, fe)
        for K, g in d.groupby("K"):
            print(f"noise={noise}px focal_err={fe:.0%} K={K}: |err| {_q(g.err)}; "
                  f"|errX| med={g.errX.abs().median():.2f} |errY| med={g.errY.abs().median():.2f}"
                  f" share<1m={np.mean(g.err < 1):.2f} sigY med={g.sigY.median():.2f}")


def _merged() -> pd.DataFrame:
    a = pd.read_parquet(derived_dir() / "arrival3d.parquet")
    s = pd.read_parquet(derived_dir() / "samples.parquet")
    return a.merge(s, on=["vid", "clip"], how="left", suffixes=("", "_s"))


def _world(df: pd.DataFrame, dcol: str, wcol: str) -> np.ndarray:
    out = np.full((len(df), 2), np.nan)
    for i, (d, w, side) in enumerate(zip(df[dcol], df[wcol], df.attack_from)):
        if np.isfinite(d) and np.isfinite(w):
            out[i] = canonical_to_world(np.array([d, w]), side)
    return out


def run_real() -> None:
    m = _merged()
    print("quality:", m.quality.value_counts().to_dict(), "of", len(m))
    print("fps per video:", m.groupby("fps").vid.nunique().to_dict())
    print("focal (clip median):", _q(m.focal))
    good = m[m.quality.isin(["good", "approx"])]
    print("(d) contact Z good+approx:", _q(good.contact_Z), " speed:", _q(good.speed))
    floor = m[(m.arr_floor == True) & (m.arr_block_touch != True)]  # noqa: E712
    obs = _world(floor, "arr_d", "arr_w")
    print(f"(b) floor-landing clips: {len(floor)}")
    for K in (3, 4, 5, 6):
        e = floor[[f"k{K}_land0_X", f"k{K}_land0_Y"]].to_numpy() - obs
        ok = np.isfinite(e).all(axis=1)
        if ok.any():
            print(f"  K={K}: |err| {_q(pd.Series(np.hypot(*e[ok].T)))} |eX| med="
                  f"{np.median(np.abs(e[ok, 0])):.2f} |eY| med={np.median(np.abs(e[ok, 1])):.2f}")
    e = floor[["land0_X", "land0_Y"]].to_numpy() - obs
    ok = np.isfinite(e).all(axis=1)
    print(f"  full window: |err| {_q(pd.Series(np.hypot(*e[ok].T)))}")
    dug = m[m.arr_track_role.isin(["digL", "digM", "digR", "off"]) & (m.arr_floor != True)]  # noqa: E712
    feet = _world(dug, "arr_d", "arr_w")
    print(f"(c) touched-by-defender clips: {len(dug)}")
    for pre in ("", "k4_", "k6_"):
        cols = [f"{pre}touch_X", f"{pre}touch_Y", f"{pre}touch_Z"]
        if cols[0] not in dug:
            continue
        p = dug[cols].to_numpy()
        hd = np.hypot(*(p[:, :2] - feet).T)
        ok = np.isfinite(hd)
        reach = (hd < 1.5) & (p[:, 2] > -0.2) & (p[:, 2] < 1.5)
        print(f"  {pre or 'full '}: horiz {_q(pd.Series(hd[ok]))} Z {_q(pd.Series(p[ok, 2]))}"
              f" within-reach={np.mean(reach[ok]):.2f}")
    _compare(m)


def _compare(m: pd.DataFrame) -> None:
    g = m[m.quality.isin(["good", "approx"]) & m.arr_d.notna()]
    dist = np.hypot(g.arr3d_d - g.arr_d, g.arr3d_w - g.arr_w)
    print("3D vs current arrival (good+approx):", _q(dist), " mean=%.2f" % dist.mean())
    near3, near0 = [], []
    for _, r in g.iterrows():
        dg = np.array([[r[f"dig{k}_d"], r[f"dig{k}_w"]] for k in "LMR"])
        dg = dg[np.isfinite(dg).all(axis=1)]
        if len(dg):
            near3.append(np.min(np.hypot(*(dg - [r.arr3d_d, r.arr3d_w]).T)))
            near0.append(np.min(np.hypot(*(dg - [r.arr_d, r.arr_w]).T)))
    print("nearest digger: 3D", _q(pd.Series(near3)), "| current", _q(pd.Series(near0)))


def run_audit(n: int) -> None:
    import cv2
    sys.path.insert(0, str(Path(__file__).parent))
    from run_ball3d import load_clip
    from vbghost.io.frames import load_frame
    m = _merged()
    out = derived_dir() / "ball3d_audit"
    out.mkdir(exist_ok=True)
    pick = pd.concat([m[m.quality == q].sample(min(n // 3 + 1, (m.quality == q).sum()),
                                                random_state=3) for q in ("good", "approx", "none")])
    for r in pick.head(n).itertuples():
        cams, _, ball = load_clip(r.vid, r.clip, r.img_w, r.img_h)
        i = int(r.c) + 2
        img = load_frame(r.vid, r.clip, i).copy()
        cam = cams[i]
        for j, b in enumerate(ball):
            if np.isfinite(b).all():
                col = (0, 255, 255) if j > r.c else (180, 180, 180)
                cv2.circle(img, (int(b[0]), int(b[1])), 4, col, -1)
        if cam is not None and np.isfinite(r.contact_Z):
            ts = np.linspace(0, max(r.tof0_frames, 1) / r.fps if np.isfinite(r.tof0_frames) else 1, 40)
            pts = project(cam.P, simulate(np.array([r.contact_X, r.contact_Y, r.contact_Z]),
                                          np.array([r.v0_X, r.v0_Y, r.v0_Z]), ts))
            pts = pts[np.isfinite(pts).all(axis=1)].astype(int)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 0, 255), 2)
            for X, Y, z, colr in ((r.land0_X, r.land0_Y, 0.0, (0, 0, 255)),
                                  (r.land_dig_X, r.land_dig_Y, 0.0, (255, 0, 0))):
                if np.isfinite(X):
                    u = project(cam.P, np.array([X, Y, z]))
                    if np.isfinite(u).all():
                        cv2.drawMarker(img, tuple(int(v) for v in u), colr, cv2.MARKER_CROSS, 24, 3)
            if np.isfinite(r.arr_d):
                X, Y = canonical_to_world(np.array([r.arr_d, r.arr_w]), r.attack_from)
                u = project(cam.P, np.array([X, Y, 0.0]))
                if np.isfinite(u).all():
                    cv2.drawMarker(img, tuple(int(v) for v in u), (0, 255, 0), cv2.MARKER_DIAMOND, 20, 3)
        txt = f"{r.vid}/{r.clip} {r.quality} n={r.n_obs} rmse={r.rmse_px:.1f} zc={r.contact_Z:.2f} {r.flags}"
        cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"{r.vid}_{r.clip}_{r.quality}.jpg"), img)
    print("wrote", len(pick.head(n)), "images to", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["synth", "real", "audit"])
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "synth":
        run_synth(a.n or 300)
    elif a.cmd == "real":
        run_real()
    else:
        run_audit(a.n or 8)


if __name__ == "__main__":
    main()
