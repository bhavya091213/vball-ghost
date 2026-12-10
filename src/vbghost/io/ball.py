"""Ball centre per frame from the extras ball annotation.

Format: 41 lines ``x y`` (image px, ball centre); ``0 0`` = not visible. Occluded or
motion-blurred balls are sometimes filled in by the annotators. Verified: all 4830
files have exactly 41 lines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vbghost.config import N_FRAMES, ball_file


def parse_ball_file(path: Path) -> np.ndarray:
    """Return ball [41, 2] float64 with NaN rows where the ball is not visible."""
    lines = [ln.split() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    lines = [t for t in lines if t]
    if len(lines) != N_FRAMES:
        raise ValueError(f"{path}: expected {N_FRAMES} lines, got {len(lines)}")
    try:
        arr = np.array([[float(t[0]), float(t[1])] for t in lines], dtype=np.float64)
    except (ValueError, IndexError) as exc:
        raise ValueError(f"{path}: malformed ball line ({exc})") from exc
    invisible = (arr[:, 0] == 0) & (arr[:, 1] == 0)
    arr[invisible] = np.nan
    return arr


def load_ball(vid: int, clip: int) -> np.ndarray:
    """Ball track [41, 2] for ``(vid, clip)`` (NaN = not visible)."""
    path = ball_file(vid, clip)
    if not path.is_file():
        raise FileNotFoundError(f"No ball file for vid={vid} clip={clip}: {path}")
    return parse_ball_file(path)
