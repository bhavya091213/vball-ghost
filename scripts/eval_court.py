"""Evaluate derived/court homographies.

1. EPFL ground truth (videos 1, 2, 28, 29): per frame, court-landmark error in metres
   (corners + net ends mapped through H_est o H_gt^-1) and player-position error
   (EPFL image foot points -> H_est vs EPFL world positions).
2. Dataset-wide sanity: fraction of clips/frames ok, fraction of player feet inside the
   court (1 m margin), median players per half, per-video ok rate (failed video ids).

  python scripts/eval_court.py [--court-dir DIR] [--threshold 0.4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vbghost.geometry.homography import apply_h, corner_error_m  # noqa: E402

DATA = Path(os.environ.get("VBGHOST_DATA", r"D:\Data\vball-ghost-defender"))
EPFL = DATA / "extras" / "epfl" / "final_version"
TRACK = DATA / "extras" / "tracking" / "volleyball_tracking_annotation"
# EPFL world (a across, b along, origin court centre) -> ours: X = 9 - b, Y = a + 4.5
# (verified on all 4 videos: a = -4.5 is the near sideline, b = +9 the image-left end).
EPFL_TO_OURS = np.array([[0.0, -1.0, 9.0], [1.0, 0.0, 4.5], [0.0, 0.0, 1.0]])


def load_epfl_gt(vid: int) -> dict[int, np.ndarray]:
    """frame id -> GT image->world(ours) homography. Camera model x = K R^T (X - t)."""
    poses = json.loads((EPFL / str(vid) / "poses.json").read_text())
    calib = json.loads((EPFL / str(vid) / "calibration.json").read_text())
    out = {}
    for key, e in poses.items():
        R, t, K = np.array(e["R"]), np.array(e["t"]), np.array(calib[key]["K"])
        P = K @ np.c_[R.T[:, 0], R.T[:, 1], -R.T @ t]
        H = EPFL_TO_OURS @ np.linalg.inv(P)
        out[int(key.split("_")[2].split(".")[0])] = H / H[2, 2]
    return out


def epfl_report(court_dir: Path, thr: float) -> None:
    errs, perr, cov = [], [], [0, 0]
    for vid in (1, 2, 28, 29):
        gt = load_epfl_gt(vid)
        pw = json.loads((EPFL / str(vid) / "player_positions.json").read_text())
        pwi = {int(k.split("_")[2].split(".")[0]): np.array(v) for k, v in pw.items()}
        pim = json.loads((EPFL / str(vid) / "player_positions_image.json").read_text())
        for f in sorted((court_dir / str(vid)).glob("*.npz")):
            clip, z = int(f.stem), np.load(f)
            for i in range(41):
                fid = clip - 20 + i
                if fid not in gt:
                    continue
                cov[1] += 1
                use = bool(z["ok"][i]) and z["score"][i] >= thr
                if not use:
                    continue
                cov[0] += 1
                errs.append(corner_error_m(z["H"][i], gt[fid]))
                if fid in pwi and f"{fid}.jpg" in pim and len(pwi[fid]):
                    im = np.array(pim[f"{fid}.jpg"])[:, :2]
                    w = (EPFL_TO_OURS @ np.c_[pwi[fid][:, :2], np.ones(len(pwi[fid]))].T).T[:, :2]
                    est = apply_h(z["H"][i], im)
                    # EPFL lists image and world positions in different orders: match by GT H
                    gtw = apply_h(gt[fid], im)
                    j = np.argmin(np.linalg.norm(gtw[:, None] - w[None], axis=2), axis=1)
                    perr.extend(np.linalg.norm(est - w[j], axis=1))
    if not errs:
        print("EPFL: no evaluated frames")
        return
    e, p = np.array(errs), np.array(perr)
    print(f"EPFL frames used {cov[0]}/{cov[1]} ({cov[0] / max(cov[1], 1):.0%})")
    print(f"  landmark error m: median {np.median(e):.2f}  p90 {np.percentile(e, 90):.2f}  "
          f"frac<0.5m {np.mean(e < 0.5):.0%}")
    if len(p):
        print(f"  player error m:   median {np.median(p):.2f}  p90 {np.percentile(p, 90):.2f}  "
              f"frac<0.5m {np.mean(p < 0.5):.0%}")


def sanity_report(court_dir: Path, thr: float) -> None:
    clip_ok, inside, per_half, per_video = [], [], [], {}
    for vdir in sorted((d for d in court_dir.iterdir() if d.is_dir()), key=lambda d: int(d.name)):
        vid = int(vdir.name)
        for f in vdir.glob("*.npz"):
            z, clip = np.load(f), int(f.stem)
            good = z["ok"] & (z["score"] >= thr)
            ok = bool(good[20])
            clip_ok.append(ok)
            per_video.setdefault(vid, []).append(ok)
            p = TRACK / str(vid) / str(clip) / f"{clip}.txt"
            if not ok or not p.exists():
                continue
            a = np.loadtxt(p, usecols=(1, 2, 3, 4, 5, 6), ndmin=2)
            a = a[(a[:, 4] == clip) & (a[:, 5] == 0)]
            if len(a) == 0:
                continue
            w = apply_h(z["H"][20], np.c_[(a[:, 0] + a[:, 2]) / 2, a[:, 3]])
            inside.extend((w[:, 0] > -1) & (w[:, 0] < 19) & (w[:, 1] > -1) & (w[:, 1] < 10))
            per_half.extend([np.sum(w[:, 0] < 9), np.sum(w[:, 0] >= 9)])
    if not clip_ok:
        print("no clips")
        return
    print(f"clips ok (annotated frame, score>={thr}): {np.mean(clip_ok):.1%} of {len(clip_ok)}")
    print(f"player feet inside court +1 m: {np.mean(inside):.1%}; median players per half "
          f"{np.median(per_half) if per_half else float('nan')}")
    bad = {v: f"{np.mean(o):.0%}" for v, o in per_video.items() if np.mean(o) < 0.5}
    print(f"videos with <50% ok clips: {bad}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--court-dir", type=Path, default=DATA / "derived" / "court")
    ap.add_argument("--threshold", type=float, default=0.4)
    args = ap.parse_args()
    epfl_report(args.court_dir, args.threshold)
    sanity_report(args.court_dir, args.threshold)


if __name__ == "__main__":
    main()
