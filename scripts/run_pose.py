"""Run RTMPose (onnxruntime-directml) on the ground-truth player boxes of spike clips.

Writes derived/pose/<vid>/<clip>.npz with kpts float32 [n_tracks,41,17,3] (NaN where the
track has no box) and track_ids int [n_tracks] (same order as ``vbghost.io.tracks``).
Only the frame indices that have boxes (tracking covers 10..29) are inferred. A clip
whose needed frames are missing, truncated or undecodable is skipped without writing,
so the script can simply be re-run once extraction has finished.

  .venv\\Scripts\\python.exe scripts\\run_pose.py --only-with-court
  .venv\\Scripts\\python.exe scripts\\run_pose.py --videos 0,1,10 --limit 5
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vbghost.config import (  # noqa: E402
    N_FRAMES, derived_dir, find_raw_root, frame_id, models_dir,
)
from vbghost.cv.pose_ort import PoseEstimator  # noqa: E402
from vbghost.io.annotations import list_clips  # noqa: E402
from vbghost.io.tracks import load_tracks  # noqa: E402

DEFAULT_MODEL = models_dir() / "rtmpose" / "rtmpose-l-384" / "end2end_b64.onnx"
MIN_BOX_PX = 4.0
_JPEG_EOI = b"\xff\xd9"


class IncompleteClipError(RuntimeError):
    """A frame needed by the clip is missing, truncated or cannot be decoded."""


def select_clips(activities: set[str], videos: set[int] | None,
                 only_with_court: bool) -> list[tuple[int, int]]:
    clips = list_clips()
    sel = clips[clips["group_activity"].isin(activities)]
    if videos is not None:
        sel = sel[sel["vid"].isin(videos)]
    out = [(int(v), int(c)) for v, c in zip(sel["vid"], sel["clip"])]
    if only_with_court:
        court = derived_dir() / "court"
        out = [(v, c) for v, c in out if (court / str(v) / f"{c}.npz").is_file()]
    return sorted(out)


def read_frame(path: Path) -> np.ndarray:
    """Decode a JPEG, refusing files that are absent or still being written."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise IncompleteClipError(f"missing frame {path}") from exc
    if len(data) < 1024 or _JPEG_EOI not in data[-64:]:
        raise IncompleteClipError(f"truncated frame {path}")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IncompleteClipError(f"undecodable frame {path}")
    return img


def prep_frame(est: PoseEstimator, path: Path, boxes: np.ndarray):
    return est.preprocess(read_frame(path), boxes)


def clip_boxes(vid: int, clip: int) -> tuple[np.ndarray, np.ndarray]:
    t = load_tracks(vid, clip)  # lost boxes are NaN
    b = t.boxes.copy()
    tiny = ((b[..., 2] - b[..., 0]) < MIN_BOX_PX) | ((b[..., 3] - b[..., 1]) < MIN_BOX_PX)
    b[tiny] = np.nan
    return b, np.asarray(t.track_ids, dtype=np.int64)


def submit_clip(pool: ThreadPoolExecutor, est: PoseEstimator, raw: Path, vid: int, clip: int):
    boxes, ids = clip_boxes(vid, clip)
    jobs: list[tuple[int, np.ndarray, Future]] = []
    fdir = raw / str(vid) / str(clip)
    for i in range(N_FRAMES):
        valid = np.flatnonzero(~np.isnan(boxes[:, i]).any(axis=1))
        if valid.size:
            path = fdir / f"{frame_id(clip, i)}.jpg"
            jobs.append((i, valid, pool.submit(prep_frame, est, path, boxes[valid, i])))
    return vid, clip, ids, jobs


def finish_clip(est: PoseEstimator, item, out_dir: Path) -> int:
    """Infer and write one clip; returns crops (raises IncompleteClipError, no write)."""
    vid, clip, ids, jobs = item
    errors = [f.exception() for _, _, f in jobs]
    bad = next((e for e in errors if e is not None), None)
    if bad is not None:
        raise bad if isinstance(bad, IncompleteClipError) else IncompleteClipError(str(bad))
    if not jobs:
        raise IncompleteClipError(f"no boxes for {vid}/{clip}")
    parts = [(i, v, f.result()) for i, v, f in jobs]
    res = est.predict(*(np.concatenate([p[2][k] for p in parts]) for k in range(3)))
    kpts = np.full((len(ids), N_FRAMES, 17, 3), np.nan, dtype=np.float32)
    s = 0
    for i, valid, _ in parts:
        kpts[valid, i] = res[s: s + len(valid)]
        s += len(valid)
    dst = out_dir / str(vid) / f"{clip}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, kpts=kpts, track_ids=ids)
    os.replace(tmp, dst)
    return s


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--activities", default="l_spike,r_spike")
    ap.add_argument("--videos", default=None, help="comma-separated video ids")
    ap.add_argument("--only-with-court", action="store_true",
                    help="only clips with derived/court/<vid>/<clip>.npz")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lookahead", type=int, default=3, help="clips prefetched ahead")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    videos = None if a.videos is None else {int(v) for v in a.videos.split(",") if v.strip()}
    raw = find_raw_root()
    out_dir = derived_dir() / "pose"
    clips = select_clips(set(a.activities.split(",")), videos, a.only_with_court)
    todo = [c for c in clips if a.overwrite or not (out_dir / str(c[0]) / f"{c[1]}.npz").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(clips)} selected clips, {len(todo)} to do", flush=True)
    if not todo:
        return 0
    est = PoseEstimator(a.model, a.batch_size)
    print("providers:", est.providers, "input", est.input_hw, "batch", est.batch_size)
    pending: deque = deque()
    crops = done = 0
    skipped: list[str] = []
    t0 = time.perf_counter()

    def drain_one() -> None:
        nonlocal crops, done
        item = pending.popleft()
        try:
            crops += finish_clip(est, item, out_dir)
            done += 1
        except IncompleteClipError as exc:
            skipped.append(f"{item[0]}/{item[1]}: {exc}")
        bar.update(1)

    with ThreadPoolExecutor(a.workers) as pool, tqdm(total=len(todo), unit="clip") as bar:
        for vid, clip in todo:
            try:
                pending.append(submit_clip(pool, est, raw, vid, clip))
            except FileNotFoundError as exc:  # no tracking annotation
                skipped.append(f"{vid}/{clip}: {exc}")
                bar.update(1)
            if len(pending) > a.lookahead:
                drain_one()
        while pending:
            drain_one()
    dt = time.perf_counter() - t0
    print(f"{done} clips written, {len(skipped)} skipped, {crops} crops in {dt:.1f}s -> "
          f"{crops / max(dt, 1e-9):.0f} crops/s")
    for s in skipped[:20]:
        print("  skipped", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
