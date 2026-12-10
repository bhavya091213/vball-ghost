"""Data-root resolution and path helpers (pipeline contract, section "Paths").

Nothing here touches the disk at import time, so the package imports even when the
raw dataset has not been downloaded yet.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

ENV_DATA_ROOT = "VBGHOST_DATA"
DEFAULT_DATA_ROOT = Path(r"D:\Data\vball-ghost-defender")

N_FRAMES = 41  # frames per clip on disk: clip-20 .. clip+20
MID = 20  # array index of the annotated (middle) frame
TRACK_FIRST_INDEX = 10  # tracking annotations cover clip-10 .. clip+9
TRACK_LAST_INDEX = 29

_SKIP_DIRS = {"_retired", "derived", "models", "extras", ".git"}


class RawDatasetNotFoundError(FileNotFoundError):
    """Raised when the raw Volleyball dataset (frames + annotations.txt) is absent."""


def data_root() -> Path:
    """Data root: env ``VBGHOST_DATA`` if set, else ``D:\\Data\\vball-ghost-defender``."""
    env = os.environ.get(ENV_DATA_ROOT, "").strip()
    return Path(env) if env else DEFAULT_DATA_ROOT


def kaggle_dir() -> Path:
    return data_root() / "kaggle"


def extras_dir() -> Path:
    return data_root() / "extras"


def derived_dir() -> Path:
    return data_root() / "derived"


def models_dir() -> Path:
    return data_root() / "models"


def retired_dir() -> Path:
    return data_root() / "_retired"


def tracking_root() -> Path:
    return extras_dir() / "tracking" / "volleyball_tracking_annotation"


def ball_root() -> Path:
    return extras_dir() / "ball" / "volleyball_ball_annotation"


def tracking_file(vid: int, clip: int) -> Path:
    return tracking_root() / str(int(vid)) / str(int(clip)) / f"{int(clip)}.txt"


def ball_file(vid: int, clip: int) -> Path:
    return ball_root() / str(int(vid)) / f"{int(clip)}.txt"


def frame_index(clip: int, frame_id: int) -> int:
    """Array index of ``frame_id`` within clip ``clip`` (index 20 = annotated frame)."""
    return int(frame_id) - (int(clip) - MID)


def frame_id(clip: int, index: int) -> int:
    """Inverse of :func:`frame_index`."""
    return int(clip) - MID + int(index)


def _is_raw_root(candidate: Path) -> bool:
    """A raw root holds numeric video dirs, at least one with an ``annotations.txt``."""
    try:
        for child in candidate.iterdir():
            if child.is_dir() and child.name.isdigit() and (child / "annotations.txt").is_file():
                return True
    except OSError:
        return False
    return False


def _search_raw_root(base: Path, max_depth: int) -> Path | None:
    frontier = [base]
    for _ in range(max_depth + 1):
        next_frontier: list[Path] = []
        for directory in sorted(frontier):
            if _is_raw_root(directory):
                return directory
            try:
                subdirs = [p for p in directory.iterdir() if p.is_dir()]
            except OSError:
                continue
            # Numeric dirs are usually video/clip dirs of a non-raw layout; do not descend
            # into those. A lone numeric dir (Kaggle's ``versions\1``) is a layout level.
            numeric = [p for p in subdirs if p.name.isdigit()]
            next_frontier.extend(
                p
                for p in subdirs
                if p.name not in _SKIP_DIRS and (not p.name.isdigit() or len(numeric) <= 2)
            )
        frontier = next_frontier
        if not frontier:
            break
    return None


@lru_cache(maxsize=4)
def _cached_raw_root(base: str, max_depth: int) -> Path | None:
    return _search_raw_root(Path(base), max_depth)


def find_raw_root(base: Path | None = None, max_depth: int = 9, use_cache: bool = True) -> Path:
    """Locate the directory containing ``<vid>/annotations.txt`` under ``kaggle\\``.

    Searches breadth-first (so it works whatever extraction layout the download lands
    in) and raises :class:`RawDatasetNotFoundError` with a clear message if absent.
    A negative result is never cached.
    """
    search_base = Path(base) if base is not None else kaggle_dir()
    if not search_base.is_dir():
        raise RawDatasetNotFoundError(
            f"Raw dataset directory {search_base} does not exist; download/extract the "
            "Volleyball dataset there (or set VBGHOST_DATA)."
        )
    if use_cache:
        found = _cached_raw_root(str(search_base.resolve()), max_depth)
        if found is None:
            _cached_raw_root.cache_clear()
    else:
        found = _search_raw_root(search_base, max_depth)
    if found is None:
        raise RawDatasetNotFoundError(
            f"No '<vid>/annotations.txt' layout found under {search_base} (depth <= "
            f"{max_depth}). The raw frames are probably not extracted yet."
        )
    return found


def raw_dataset_available(base: Path | None = None) -> bool:
    try:
        find_raw_root(base, use_cache=False)
    except RawDatasetNotFoundError:
        return False
    return True
