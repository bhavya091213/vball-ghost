"""Stylised 2.5-D "3-D reconstruction" replays of spike clips (one mp4 per camera path),
a side-by-side broadcast | replay mp4 and "what the model sees" passes per clip.

    .venv\\Scripts\\python.exe scripts\\make_replay3d.py [--clips 48:7375,46:21980]
        [--radius 1.0] [--path all] [--ghosts <parquet>] [--out paper\\video\\replay3d]
        [--workers 4] [--check]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vbghost import config
from vbghost.viz.video import VideoWriter
from vbghost.viz.video_scene import build_scene
from vbghost.viz3d import passes
from vbghost.viz3d import style as st
from vbghost.viz3d.camera_path import OUT_FPS, PATHS, make_shot
from vbghost.viz3d.compose import render_frame
from vbghost.viz3d.scene import build_scene3d

log = logging.getLogger("make_replay3d")
REPO = Path(__file__).resolve().parents[1]
SIZE = (1920, 1080)
HALF = (960, 540)


def parse_clips(text: str | None) -> list[tuple[int, int]] | None:
    if not text:
        return None
    try:
        return [(int(a), int(b)) for a, b in (p.split(":") for p in text.split(",") if p.strip())]
    except ValueError as exc:
        raise SystemExit(f"--clips must look like vid:clip,vid:clip ({exc})") from exc


def _row(df: pd.DataFrame | None, vid: int, clip: int) -> pd.Series | None:
    if df is None:
        return None
    hit = df[(df["vid"] == vid) & (df["clip"] == clip)]
    return hit.iloc[0] if len(hit) else None


def select_miss_clips(n: int = 4) -> list[tuple[int, int]]:
    """Not-dug clips from miss_clips.csv: reliable landing, one per zone, both attack
    directions, preferring a good/approx 3-D ball fit and a high court score."""
    m = pd.read_csv(config.derived_dir() / "results" / "miss_clips.csv")
    a = pd.read_parquet(config.derived_dir() / "arrival3d.parquet")[["vid", "clip", "quality"]]
    q = m[m["reliable_landing"].astype(bool)].merge(a, on=["vid", "clip"], how="left")
    q = q.assign(_fit=q["quality"].map({"good": 2, "approx": 1}).fillna(0))
    q = q.sort_values(["_fit", "court_score"], ascending=False)
    picked: list[pd.Series] = []
    for _, r in q.iterrows():
        if len(picked) >= n:
            break
        if r["zone"] in {p["zone"] for p in picked}:
            continue
        dirs = {p["attack_from"] for p in picked}
        if len(picked) == n - 1 and len(dirs) == 1 and r["attack_from"] in dirs:
            continue  # keep both attack directions
        picked.append(r)
    return [(int(r["vid"]), int(r["clip"])) for r in picked]


def _write(path: Path, frames, size=SIZE) -> int:
    w = VideoWriter(path, size, fps=OUT_FPS)
    try:
        return w.write_all(frames)
    finally:
        w.close()


def _letterbox(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(size[0] / w, size[1] / h)
    r = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((size[1], size[0], 3), np.uint8)
    y, x = (size[1] - r.shape[0]) // 2, (size[0] - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def side_by_side(S, shot):
    sc = S.clip
    for i, tau in enumerate(shot.taus):
        t = int(round(tau))
        real = sc.images[t] if sc.images[t] is not None else sc.images[sc.frames[0]]
        right = render_frame(S, shot, i, size=HALF, hud=False)
        canvas = st.background(SIZE).copy()
        canvas[270:810, 0:960] = _letterbox(real, HALF)
        canvas[270:810, 960:1920] = right
        yield st.text_items(canvas, [
            (f"MATCH {sc.vid} / CLIP {sc.clip}", (40, 120), 30, st.TEXT),
            ("left: broadcast frame    right: 3-D replay from the recovered broadcast camera",
             (40, 170), 20, st.TEXT_DIM),
            ("broadcast", (40, 830), 18, st.TEXT_DIM), ("reconstruction", (1000, 830), 18, st.TEXT_DIM),
            (f"t {(tau - sc.c) / 25.0:+.2f} s", (1700, 120), 26, st.TEXT),
            (S.gap_text or "", (1000, 870), 18, st.LAND)])


def check_frames(S, out_dir: Path) -> None:
    """First-frame overlay against the broadcast frame + a few stills per path."""
    shot = make_shot("broadcast_to_high", S.info, SIZE)
    img = render_frame(S, shot, 0)
    real = cv2.resize(S.clip.images[int(round(shot.taus[0]))], SIZE)
    cv2.imwrite(str(out_dir / "check_overlay_first_frame.png"), cv2.addWeighted(real, 0.5, img, 0.7, 0))
    for p in PATHS:
        sh = make_shot(p, S.info, SIZE)
        for f in (0.3, 0.7):
            i = int(f * (len(sh.taus) - 1))
            cv2.imwrite(str(out_dir / f"check_{p}_{i:03d}.png"), render_frame(S, sh, i))


def render_clip(job: dict) -> dict:
    cv2.setNumThreads(2)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    vid, clip, r = job["vid"], job["clip"], job["radius"]
    t_start = time.time()
    g = pd.read_parquet(job["ghosts"])
    samples = pd.read_parquet(config.derived_dir() / "samples.parquet")
    arcs = pd.read_parquet(config.derived_dir() / "arrival3d.parquet")
    row, sample = _row(g, vid, clip), _row(samples, vid, clip)
    if row is None or sample is None:
        return {"clip": f"{vid}:{clip}", "error": "missing from ghosts or samples"}
    arc_row = _row(arcs, vid, clip)
    sc = build_scene(row, sample, r, config.find_raw_root(), arc_row)
    S = build_scene3d(sc, sample, arc_row, row, r)
    out_dir = Path(job["out"]) / f"{vid}_{clip}"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_built = time.time()
    res = {"clip": f"{vid}:{clip}", "zone": sc.zone, "from": sc.attack_from, "ball": S.ball_mode,
           "build_s": round(t_built - t_start, 1), "files": {}}
    if job["check"]:
        check_frames(S, out_dir)
    for p in job["paths"]:
        shot = make_shot(p, S.info, SIZE)
        n = _write(out_dir / f"{p}.mp4", (render_frame(S, shot, i) for i in range(len(shot.taus))))
        res["files"][f"{p}.mp4"] = round(n / OUT_FPS, 1)
    if job["extras"]:
        shot = make_shot("broadcast_to_high", S.info, SIZE)
        n = _write(out_dir / "side_by_side.mp4", side_by_side(S, shot))
        res["files"]["side_by_side.mp4"] = round(n / OUT_FPS, 1)
        for name, gen in (("pass_pose", passes.pose_pass), ("pass_court", passes.court_pass),
                          ("pass_tactical", passes.tactical_pass)):
            n = _write(out_dir / f"{name}.mp4", gen(S))
            res["files"][f"{name}.mp4"] = round(n / OUT_FPS, 1)
    res["total_s"] = round(time.time() - t_start, 1)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", default=None, help="vid:clip,... (default: auto from miss_clips.csv)")
    ap.add_argument("--radius", default="1.0")
    ap.add_argument("--path", default="all", choices=PATHS + ("all",))
    ap.add_argument("--ghosts", type=Path,
                    default=config.derived_dir() / "results" / "ghosts_hindsight.parquet")
    ap.add_argument("--out", type=Path, default=REPO / "paper" / "video" / "replay3d")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-extras", action="store_true", help="skip side-by-side and passes")
    ap.add_argument("--check", action="store_true", help="also write check PNGs per clip")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not args.ghosts.is_file():
        raise SystemExit(f"ghost table {args.ghosts} not found")
    r = f"{float(args.radius):.1f}"
    clips = parse_clips(args.clips) or select_miss_clips()
    paths = PATHS if args.path == "all" else (args.path,)
    jobs = [dict(vid=v, clip=c, radius=r, ghosts=str(args.ghosts), out=str(args.out), paths=paths,
                 extras=not args.no_extras, check=args.check) for v, c in clips]
    log.info("rendering %s with paths %s -> %s", clips, paths, args.out)
    with Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(render_clip, jobs)
    for res in results:
        log.info("%s", res)
    return 1 if any("error" in res for res in results) else 0


if __name__ == "__main__":
    sys.exit(main())
