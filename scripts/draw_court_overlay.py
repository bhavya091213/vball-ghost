"""Draw the projected court lines (from derived/court/<vid>/<clip>.npz) on a frame, for QA.

Usage:
  python scripts/draw_court_overlay.py --vid 1 --clip 9530 [--index 20] [--out file.jpg]
  python scripts/draw_court_overlay.py --sample 6 --out-dir <dir>   # random ok clips
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vbghost.geometry.homography import COURT_LINES, apply_h  # noqa: E402

DATA = Path(os.environ.get("VBGHOST_DATA", r"D:\Data\vball-ghost-defender"))


def draw_court(img: np.ndarray, H: np.ndarray, color: tuple[int, int, int] = (0, 0, 255),
               label: str = "") -> np.ndarray:
    """Return a copy of ``img`` with court lines of image->world homography ``H`` drawn."""
    out = img.copy()
    Hi = np.linalg.inv(H)
    for name, (a, b) in COURT_LINES.items():
        t = np.linspace(0, 1, 60)[:, None]
        pts = apply_h(Hi, np.array(a) + t * (np.array(b) - np.array(a)))
        pts = pts[np.all(np.isfinite(pts), 1) & np.all(np.abs(pts) < 1e5, 1)]
        if len(pts) > 1:
            cv2.polylines(out, [pts.astype(np.int32)], False,
                          (0, 255, 255) if name == "centre" else color, 2, cv2.LINE_AA)
    if label:
        cv2.putText(out, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    return out


def frame_path(vid: int, clip: int, index: int) -> Path:
    from run_court import find_frames_root  # lazy, same folder
    return find_frames_root() / str(vid) / str(clip) / f"{clip - 20 + index}.jpg"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", type=int)
    ap.add_argument("--clip", type=int)
    ap.add_argument("--index", type=int, default=20)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--sample", type=int, default=0, help="draw N random clips (distinct videos)")
    ap.add_argument("--out-dir", type=Path, default=DATA / "derived" / "court_qa")
    ap.add_argument("--scale", type=float, default=0.5)
    args = ap.parse_args()
    court_dir = DATA / "derived" / "court"
    jobs: list[tuple[int, int]] = []
    if args.sample:
        vids = [d for d in court_dir.iterdir() if d.is_dir()]
        random.Random(0).shuffle(vids)
        for d in vids[:args.sample]:
            files = sorted(d.glob("*.npz"))
            jobs.append((int(d.name), int(random.Random(1).choice(files).stem)))
    else:
        jobs.append((args.vid, args.clip))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for vid, clip in jobs:
        z = np.load(court_dir / str(vid) / f"{clip}.npz")
        i = args.index
        img = cv2.imread(str(frame_path(vid, clip, i)))
        if img is None:
            print(f"missing frame for {vid}/{clip}")
            continue
        lab = f"{vid}/{clip}[{i}] ok={bool(z['ok'][i])} score={z['score'][i]:.2f}"
        out = draw_court(img, z["H"][i], label=lab) if np.all(np.isfinite(z["H"][i])) else img
        if args.scale != 1:
            out = cv2.resize(out, None, fx=args.scale, fy=args.scale)
        dst = args.out or args.out_dir / f"{vid}_{clip}_{i}.jpg"
        cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(dst)


if __name__ == "__main__":
    main()
