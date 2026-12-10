"""Load per-clip inputs from disk, build all samples, write parquet + sequences npz."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from vbghost.config import N_FRAMES, derived_dir
from vbghost.events.outcome import DEFAULT_MAX_GAP, next_clip_outcome
from vbghost.features.build import MIN_COURT_SCORE, ClipInputs, build_sample
from vbghost.io.ball import load_ball
from vbghost.io.tracks import load_tracks

BOOL_COLS = ("court_ok", "roles_valid", "touched", "arr_floor", "arr_block_touch",
             "arr_block_pass", "arr_oob", "dug", "dug_strict", "label_conflict", "usable")
FRONT_COLS = ("vid", "clip", "attack_from", "c", "contact_method", "court_ok", "court_score",
              "court_frame_score", "court_ok_frac", "court_src_gap", "roles_valid", "roles_reason", "n_def", "n_att",
              "img_w", "img_h", "usable", "unusable_reason")


def court_path(vid: int, clip: int) -> Path:
    return derived_dir() / "court" / str(int(vid)) / f"{int(clip)}.npz"


def pose_path(vid: int, clip: int) -> Path:
    return derived_dir() / "pose" / str(int(vid)) / f"{int(clip)}.npz"


def _load_npz(path: Path, keys: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict | None:
    if not path.is_file():
        return None
    with np.load(path) as z:
        missing = [k for k in keys if k not in z.files]
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}")
        return {k: z[k] for k in keys + tuple(o for o in optional if o in z.files)}


def load_court(vid: int, clip: int) -> dict | None:
    """H, ok, score (+ ``ref_score`` when the npz has it)."""
    return _load_npz(court_path(vid, clip), ("H", "ok", "score"), ("ref_score",))


def load_pose(vid: int, clip: int) -> dict | None:
    return _load_npz(pose_path(vid, clip), ("kpts", "track_ids"))


def image_size(vid: int, clip: int) -> tuple[float, float]:
    """(w, h) of the annotated frame read from the JPEG header; NaN if unavailable."""
    try:
        from PIL import Image

        from vbghost.io.frames import frame_path

        with Image.open(frame_path(vid, clip, 20)) as im:
            return float(im.size[0]), float(im.size[1])
    except (OSError, ImportError, FileNotFoundError):
        return float("nan"), float("nan")


def iter_inputs(clips: pd.DataFrame, max_gap: int = DEFAULT_MAX_GAP,
                keep: Iterable[tuple[int, int]] | None = None) -> Iterator[ClipInputs]:
    """ClipInputs for every spike clip (optionally only those in ``keep``)."""
    out = next_clip_outcome(clips, max_gap=max_gap)
    keep_set = None if keep is None else {(int(v), int(c)) for v, c in keep}
    sizes: dict[int, tuple[float, float]] = {}
    for r in out.itertuples(index=False):
        vid, clip = int(r.vid), int(r.clip)
        if keep_set is not None and (vid, clip) not in keep_set:
            continue
        try:
            ball = load_ball(vid, clip)
        except FileNotFoundError:
            ball = np.full((N_FRAMES, 2), np.nan)
        try:
            tracks = load_tracks(vid, clip)
        except FileNotFoundError:
            tracks = None
        if vid not in sizes or not np.isfinite(sizes[vid][0]):
            sizes[vid] = image_size(vid, clip)
        yield ClipInputs(vid, clip, r.attack_from, ball, tracks, load_court(vid, clip),
                         load_pose(vid, clip), sizes[vid][0], sizes[vid][1], r.outcome,
                         float(r.gap) if pd.notna(r.gap) else float("nan"))


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    front = [c for c in FRONT_COLS if c in df.columns]
    df = df[front + [c for c in df.columns if c not in front]]
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].astype("boolean")
    return df


def build_all(inputs: Iterable[ClipInputs],
              min_court_score: float = MIN_COURT_SCORE) -> tuple[pd.DataFrame, dict]:
    rows, seqs = [], []
    for inp in inputs:
        row, seq = build_sample(inp, min_court_score)
        rows.append(row)
        seqs.append(seq)
    df = to_frame(rows)
    stacked = {k: np.stack([s[k] for s in seqs]) if seqs else np.zeros((0,))
               for k in ("att_kpts", "dig_dw", "ball_px")}
    stacked["row"] = np.arange(len(df))
    return df, stacked


def write_outputs(df: pd.DataFrame, seqs: dict, out_dir: Path | None = None) -> tuple[Path, Path]:
    d = Path(out_dir) if out_dir is not None else derived_dir()
    d.mkdir(parents=True, exist_ok=True)
    pq, npz = d / "samples.parquet", d / "sequences.npz"
    df.to_parquet(pq, index=False)
    np.savez_compressed(npz, **seqs)
    return pq, npz
