"""Per-frame court homographies for every clip -> derived/court/<vid>/<clip>.npz.

Per clip: register a few key frames with the line-based solver (white lines on the
floor + player feet + the keypoint model's net points to fix the X assignment), take
the best one as reference, propagate to all 41 frames by ORB frame-to-frame homographies
(players masked), refine each frame on its own lines, score, and smooth in time.

  python scripts/run_court.py [--activities l_spike,r_spike|all] [--limit N] [--overwrite]
                              [--workers 10] [--loop] [--no-prior]

The runner uses the fast per-clip path (vbghost.cv.court_clip: frames 8..32 only);
``process_clip`` below is the original full-window version, kept for reference/eval.
"""
from __future__ import annotations

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker process (set before numpy)
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # OpenCL init stalls ~90 s here

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402

cv2.ocl.setUseOpenCL(False)
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vbghost.cv.court_lines import floor_mask, foot_points, register_frame  # noqa: E402
from vbghost.geometry import homography as hg  # noqa: E402

DATA = Path(os.environ.get("VBGHOST_DATA", r"D:\Data\vball-ghost-defender"))
TRACK = DATA / "extras" / "tracking" / "volleyball_tracking_annotation"
ONNX = DATA / "models" / "volley-ref-ai" / "onnx" / "court_kp_b4_640.onnx"
NET_KPTS = [2, 7, 12, 13]   # model keypoints that lie on the centre line / net (X=9)
KEY_FRAMES = [20, 10, 30, 0]
OK_THRESHOLD = 0.40         # court_score of the clip's reference registration
FRAME_THRESHOLD = 0.25      # per-frame score after propagation/refinement
EVAL_EVERY = 5              # refine/score every 5th frame (+ the annotated one)


def find_frames_root() -> Path:
    """Directory holding <vid>/<clip>/<frame>.jpg (main download, else single-file cache).
    Env ``VBGHOST_FRAMES`` or the known kagglehub layout avoid a slow recursive glob."""
    known = [Path(os.environ["VBGHOST_FRAMES"])] if os.environ.get("VBGHOST_FRAMES") else []
    known.append(DATA / "kaggle" / "datasets" / "ahmedmohamed365" / "volleyball" / "versions" / "1"
                 / "volleyball_" / "videos")
    for k in known:
        if (k / "0").is_dir() or (k / "1").is_dir():
            return k
    for base in (DATA / "kaggle", DATA / "kaggle_single"):
        hits = sorted(h for h in base.glob("**/videos/0") if not any(p.startswith(".") for p in h.parts)) if base.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError(f"no extracted videos/ folder under {DATA}")


def list_clips(frames_root: Path, activities: set[str] | None) -> list[tuple[int, int]]:
    out = []
    for vdir in sorted((d for d in frames_root.iterdir() if d.name.isdigit()), key=lambda d: int(d.name)):
        acts: dict[int, str] = {}
        ann = vdir / "annotations.txt"
        if ann.exists():
            for line in ann.read_text().splitlines():
                parts = line.split()
                if len(parts) > 1:
                    acts[int(parts[0].split(".")[0])] = parts[1].lower().replace("-", "_")  # l-spike vs r_spike
        for cdir in sorted((d for d in vdir.iterdir() if d.name.isdigit()), key=lambda d: int(d.name)):
            c = int(cdir.name)
            if activities is None or acts.get(c) in activities:
                out.append((int(vdir.name), c))
    return out


def load_boxes(vid: int, clip: int) -> dict[int, np.ndarray]:
    p = TRACK / str(vid) / str(clip) / f"{clip}.txt"
    if not p.exists():
        return {}
    a = np.loadtxt(p, usecols=(1, 2, 3, 4, 5, 6), ndmin=2)
    a = a[a[:, 5] == 0]
    return {int(f): a[a[:, 4] == f, :4] for f in np.unique(a[:, 4])}


def boxes_for(boxes: dict[int, np.ndarray], frame: int) -> np.ndarray | None:
    if not boxes:
        return None
    k = min(boxes, key=lambda f: abs(f - frame))
    return boxes[k]


def process_clip(frames_root: Path, vid: int, clip: int, kp_model) -> dict[str, np.ndarray]:
    T = 41
    imgs = [cv2.imread(str(frames_root / str(vid) / str(clip) / f"{clip - 20 + i}.jpg")) for i in range(T)]
    boxes = load_boxes(vid, clip)
    H = np.full((T, 3, 3), np.nan)
    score = np.zeros(T)
    keys = [i for i in KEY_FRAMES if imgs[i] is not None]
    if not keys:
        return {"H": H, "ok": np.zeros(T, bool), "score": score}
    kps = kp_model.predict([imgs[i] for i in keys])
    best = (None, 0.0, -1)
    for i, kp in zip(keys, kps):
        Hi, s, _ = register_frame(imgs[i], boxes_for(boxes, clip - 20 + i), net_pts=kp.kpts[NET_KPTS, :2])
        if Hi is not None and s > best[1]:
            best = (Hi, s, i)
        if best[1] > 0.6:
            break
    H_ref, s_ref, ref = best
    if H_ref is None:
        return {"H": H, "ok": np.zeros(T, bool), "score": score}
    net_ref = kps[keys.index(ref)].kpts[NET_KPTS, :2]
    shape = imgs[ref].shape[:2]
    masks = [None if im is None else hg.player_free_mask(shape, boxes_for(boxes, clip - 20 + i))
             for i, im in enumerate(imgs)]
    pair = [None if imgs[i] is None or imgs[i + 1] is None else
            hg.frame_to_frame(imgs[i], imgs[i + 1], masks[i], masks[i + 1])[0] for i in range(T - 1)]
    chain = hg.chain_homographies(H_ref, ref, pair)
    evaluated = np.zeros(T, bool)
    for i, Hc in enumerate(chain):
        if Hc is None or imgs[i] is None:
            continue
        H[i] = Hc
        if i % EVAL_EVERY and i != 20:
            continue  # in-between frames keep the chained H (smoothed below)
        evaluated[i] = True
        b = boxes_for(boxes, clip - 20 + i)
        ev = hg.LineEvidence.from_image(imgs[i], b, floor_mask(imgs[i], foot_points(b)))
        Hr = hg.refine_to_lines(Hc, ev, iters=3, radii=(8, 5, 4))
        # net points move with the camera: carry them from the reference frame
        net_i = hg.apply_h(np.linalg.inv(Hc) @ H_ref, net_ref)
        s_r, _ = hg.court_score(Hr, ev, foot_points(b), net_pts=net_i)
        s_c, _ = hg.court_score(Hc, ev, foot_points(b), net_pts=net_i)
        H[i], score[i] = (Hr, s_r) if s_r >= s_c else (Hc, s_c)
    ev_idx = np.flatnonzero(evaluated)
    if len(ev_idx):  # in-between frames inherit the nearest evaluated frame's score
        near = ev_idx[np.argmin(np.abs(np.arange(T)[:, None] - ev_idx[None]), axis=1)]
        score = np.where(evaluated, score, np.where(np.isfinite(H[:, 0, 0]), score[near], 0.0))
    good = np.isfinite(H[:, 0, 0]) & (score >= FRAME_THRESHOLD)
    Hs = hg.smooth_homographies(H, good, sigma=1.5) if good.any() else H
    ok = np.isfinite(Hs[:, 0, 0]) & (s_ref >= OK_THRESHOLD) & good.any()
    # score[i] = min(reference registration score, this frame's own line score)
    score = np.where(np.isfinite(Hs[:, 0, 0]), np.minimum(score, s_ref), 0.0)
    return {"H": Hs, "ok": ok, "score": score, "ref_score": np.float64(s_ref), "ref_index": np.int64(ref)}


def save_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


N_VIDEOS = 55
CHUNK = 6                 # clips of one video per worker task (contiguous data, prior reuse)
SETTLE_S = 20.0           # frames must be this old (s) before a clip counts as extracted

_W: dict = {}             # per-worker state (keypoint model, frames root, out dir)


def clip_ready(frames_root: Path, vid: int, clip: int, now: float) -> bool:
    """All 41 frames on disk and none written in the last SETTLE_S seconds."""
    d = frames_root / str(vid) / str(clip)
    try:
        mt = [os.stat(d / f"{clip - 20 + i}.jpg").st_mtime for i in range(41)]
    except OSError:
        return False
    return now - max(mt) > SETTLE_S


def _worker_init(frames_root: str, out_dir: str, use_prior: bool) -> None:
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    from vbghost.cv.court_kp_ort import CourtKeypointModel
    _W.update(root=Path(frames_root), out=Path(out_dir), prior=use_prior,
              model=CourtKeypointModel(ONNX, threads=1))


def _run_chunk(chunk: list[tuple[int, int]]) -> list[tuple[int, int, str, float]]:
    """Process clips of one video in order. Returns (vid, clip, status, seconds)."""
    from vbghost.cv.court_clip import frame_paths, process_clip_fast
    root, out, model = _W["root"], _W["out"], _W["model"]
    res, prior = [], None
    for vid, clip in chunk:
        t0 = time.time()
        dst = out / str(vid) / f"{clip}.npz"
        if dst.exists():  # another (old) process finished it meanwhile
            res.append((vid, clip, "exists", 0.0))
            continue
        try:
            paths = frame_paths(root, vid, clip)
            imgs = {i: cv2.imread(str(pth)) for i, pth in zip(range(8, 33), paths)}
            if any(im is None for im in imgs.values()):
                res.append((vid, clip, "unreadable", time.time() - t0))
                continue
            r = process_clip_fast(imgs, load_boxes(vid, clip), clip, model,
                                  prior=prior if _W["prior"] else None)
        except Exception as e:  # keep going; the failure is reported, nothing is written
            res.append((vid, clip, f"failed {e!r}", time.time() - t0))
            continue
        if not dst.exists():
            save_atomic(dst, r)
        prior = r["H"][20] if bool(r["ok"][20]) else prior
        res.append((vid, clip, "ok" if r["ok"].any() else "notok", time.time() - t0))
    return res


def _chunks(clips: list[tuple[int, int]], size: int) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = []
    for c in sorted(clips):
        if out and out[-1][-1][0] == c[0] and len(out[-1]) < size:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def _scan(args, root: Path, failed: set) -> tuple[list, int, int]:
    acts = None if args.activities == "all" else set(args.activities.split(","))
    clips = list_clips(root, acts)
    if args.videos:
        keep = {int(v) for v in args.videos.split(",")}
        clips = [c for c in clips if c[0] in keep]
    if args.clips:
        keepc = {int(c) for c in args.clips.split(",")}
        clips = [c for c in clips if c[1] in keepc]
    now = time.time()
    todo = [c for c in clips if c not in failed and
            (args.overwrite or not (args.out_dir / str(c[0]) / f"{c[1]}.npz").exists())]
    ready = [c for c in todo if clip_ready(root, *c, now)]
    n_vid = sum(1 for d in root.iterdir() if d.name.isdigit())
    return ready, len(todo) - len(ready), n_vid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activities", default="l_spike,r_spike", help="comma list or 'all'")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--videos", default="", help="optional comma list of video ids")
    ap.add_argument("--out-dir", type=Path, default=DATA / "derived" / "court")
    ap.add_argument("--clips", default="", help="optional comma list of clip ids")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--no-prior", action="store_true", help="do not reuse the previous clip's H")
    ap.add_argument("--loop", action="store_true",
                    help="re-scan until all videos are extracted and every ready clip is done")
    ap.add_argument("--rescan-s", type=float, default=60.0)
    args = ap.parse_args()
    import multiprocessing as mp

    root = find_frames_root()
    failed: set = set()
    t_start, n_done, stable = time.time(), 0, 0
    init = (str(root), str(args.out_dir), not args.no_prior)
    with mp.Pool(max(1, args.workers), initializer=_worker_init, initargs=init) as pool:
        while True:
            ready, n_wait, n_vid = _scan(args, root, failed)
            if args.limit:
                ready = ready[:args.limit]
            print(f"[court] scan: {len(ready)} ready, {n_wait} waiting for frames, "
                  f"{n_vid}/{N_VIDEOS} video folders", flush=True)
            for chunk_res in pool.imap_unordered(_run_chunk, _chunks(ready, CHUNK)):
                for vid, clip, status, sec in chunk_res:
                    if status.startswith(("failed", "unreadable")):
                        failed.add((vid, clip))
                        print(f"[court] {vid}/{clip} {status}", file=sys.stderr, flush=True)
                    elif status != "exists":
                        n_done += 1
                el = time.time() - t_start
                print(f"[court] done {n_done} in {el:.0f}s ({60 * n_done / max(el, 1):.1f} clips/min)",
                      flush=True)
            if not args.loop or args.limit:
                break
            # all folders present and nothing ready: done once nothing waits (or after
            # 10 idle scans, e.g. clips whose frames never complete)
            stable = stable + 1 if (n_vid >= N_VIDEOS and not ready) else 0
            if (stable >= 2 and n_wait == 0) or stable >= 10:
                break
            if not ready:
                time.sleep(args.rescan_s)
    print(f"[court] finished: {n_done} clips written, {len(failed)} failed, "
          f"{time.time() - t_start:.0f}s; root={root}", flush=True)


if __name__ == "__main__":
    main()
