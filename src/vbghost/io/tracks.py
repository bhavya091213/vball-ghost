"""Per-clip player tracks from the extras tracking annotation.

File format (one line per track per frame, 10 whitespace tokens):
``track_id x1 y1 x2 y2 frame_id lost grouping generated action``

Verified on all 4830 real files: every file covers exactly 20 frames, ``clip-10 ..
clip+9`` (array indices 10..29); indices 0..9 and 30..40 are always missing (NaN).
Each track has a row for every one of those 20 frames. Usually 12 tracks (ids 0..11).
``lost`` = box outside the field of view, ``grouping`` = player involved in the primary
group activity, ``generated`` = box interpolated automatically (about 80% of rows).
The action label varies over time for ~35% of tracks, so ``actions`` reports the
label at the annotated (middle) frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vbghost.config import MID, N_FRAMES, frame_index, tracking_file

ACTION_LABELS: tuple[str, ...] = (
    "blocking",
    "digging",
    "falling",
    "jumping",
    "moving",
    "setting",
    "spiking",
    "standing",
    "waiting",
)


@dataclass(frozen=True)
class ClipTracks:
    """Tracks of one clip. Frame axis has length 41 (index 20 = annotated frame)."""

    vid: int
    clip: int
    track_ids: np.ndarray  # int64 [n]
    boxes: np.ndarray  # float64 [n, 41, 4] x1 y1 x2 y2, NaN where missing
    actions: tuple[str, ...]  # label at the middle frame ('' if unavailable)
    frame_actions: np.ndarray  # object [n, 41], '' where missing
    lost: np.ndarray  # bool [n, 41]
    grouping: np.ndarray  # bool [n, 41]
    generated: np.ndarray  # bool [n, 41]
    present: np.ndarray  # bool [n, 41] a row exists in the file

    @property
    def n_tracks(self) -> int:
        return int(self.track_ids.shape[0])

    def centers(self) -> np.ndarray:
        """Box centres [n, 41, 2] (NaN where missing)."""
        b = self.boxes
        return np.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2], axis=-1)

    def feet(self) -> np.ndarray:
        """Bottom-centre points [n, 41, 2] (ground contact proxy)."""
        b = self.boxes
        return np.stack([(b[..., 0] + b[..., 2]) / 2, b[..., 3]], axis=-1)


def _parse_rows(path: Path) -> list[tuple[int, list[int], int, bool, bool, bool, str]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            tokens = line.split()
            if not tokens:
                continue
            if len(tokens) < 10:
                raise ValueError(f"{path}:{lineno}: expected 10 tokens, got {len(tokens)}")
            try:
                tid, x1, y1, x2, y2, fid, lost, grp, gen = (int(t) for t in tokens[:9])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: non-integer field ({exc})") from exc
            action = " ".join(tokens[9:])
            rows.append((tid, [x1, y1, x2, y2], fid, bool(lost), bool(grp), bool(gen), action))
    return rows


def _middle_action(frame_actions: np.ndarray, present: np.ndarray) -> str:
    """Label at index 20, else at the nearest present frame."""
    idx = np.flatnonzero(present)
    if idx.size == 0:
        return ""
    nearest = idx[np.argmin(np.abs(idx - MID))]
    return str(frame_actions[nearest])


def parse_tracks_file(path: Path, vid: int, clip: int, nan_lost: bool = True) -> ClipTracks:
    """Parse one tracking file. ``nan_lost`` sets boxes of ``lost`` rows to NaN."""
    rows = _parse_rows(Path(path))
    track_ids = np.array(sorted({r[0] for r in rows}), dtype=np.int64)
    pos = {int(t): i for i, t in enumerate(track_ids)}
    n = len(track_ids)
    boxes = np.full((n, N_FRAMES, 4), np.nan)
    frame_actions = np.full((n, N_FRAMES), "", dtype=object)
    lost = np.zeros((n, N_FRAMES), dtype=bool)
    grouping = np.zeros((n, N_FRAMES), dtype=bool)
    generated = np.zeros((n, N_FRAMES), dtype=bool)
    present = np.zeros((n, N_FRAMES), dtype=bool)
    for tid, box, fid, is_lost, grp, gen, action in rows:
        i = frame_index(clip, fid)
        if not 0 <= i < N_FRAMES:
            continue  # outside the 41-frame window
        k = pos[tid]
        present[k, i] = True
        lost[k, i], grouping[k, i], generated[k, i] = is_lost, grp, gen
        frame_actions[k, i] = action
        if not (is_lost and nan_lost):
            boxes[k, i] = box
    actions = tuple(_middle_action(frame_actions[k], present[k]) for k in range(n))
    return ClipTracks(
        vid=int(vid),
        clip=int(clip),
        track_ids=track_ids,
        boxes=boxes,
        actions=actions,
        frame_actions=frame_actions,
        lost=lost,
        grouping=grouping,
        generated=generated,
        present=present,
    )


def load_tracks(vid: int, clip: int, nan_lost: bool = True) -> ClipTracks:
    """Load tracks for ``(vid, clip)`` from the extras tracking annotation."""
    path = tracking_file(vid, clip)
    if not path.is_file():
        raise FileNotFoundError(f"No tracking file for vid={vid} clip={clip}: {path}")
    return parse_tracks_file(path, vid, clip, nan_lost=nan_lost)


def list_tracked_clips() -> list[tuple[int, int]]:
    """All ``(vid, clip)`` with a tracking file, sorted. Needs only the extras."""
    from vbghost.config import tracking_root

    root = tracking_root()
    if not root.is_dir():
        raise FileNotFoundError(f"Tracking annotation root not found: {root}")
    out = []
    for vdir in root.iterdir():
        if not (vdir.is_dir() and vdir.name.isdigit()):
            continue
        for cdir in vdir.iterdir():
            if cdir.name.isdigit() and (cdir / f"{cdir.name}.txt").is_file():
                out.append((int(vdir.name), int(cdir.name)))
    return sorted(out)
