"""Frame path lookup and loading: ``<raw_root>/<vid>/<clip>/<frame_id>.jpg``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vbghost.config import N_FRAMES, find_raw_root, frame_id


def clip_dir(vid: int, clip: int, raw_root: Path | None = None) -> Path:
    root = Path(raw_root) if raw_root is not None else find_raw_root()
    return root / str(int(vid)) / str(int(clip))


def frame_path(vid: int, clip: int, index: int, raw_root: Path | None = None) -> Path:
    """Path of the frame at array ``index`` (0..40; 20 = annotated frame)."""
    if not 0 <= int(index) < N_FRAMES:
        raise IndexError(f"frame index {index} outside 0..{N_FRAMES - 1}")
    return clip_dir(vid, clip, raw_root) / f"{frame_id(clip, index)}.jpg"


def clip_frame_paths(vid: int, clip: int, raw_root: Path | None = None) -> list[Path]:
    return [frame_path(vid, clip, i, raw_root) for i in range(N_FRAMES)]


def load_frame(vid: int, clip: int, index: int, raw_root: Path | None = None) -> np.ndarray:
    """Load a BGR uint8 frame with OpenCV; raises if missing or unreadable."""
    import cv2  # imported lazily: keeps package import cheap

    path = frame_path(vid, clip, index, raw_root)
    if not path.is_file():
        raise FileNotFoundError(f"Frame not found: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"OpenCV could not decode {path}")
    return img
