"""Parser for the raw dataset's per-video ``annotations.txt``.

Expected line: ``{frame_id}.jpg {group_activity} {player}*`` where each player is 5
tokens. The README is ambiguous about the order inside a player, so the parser accepts
both ``x y w h action`` and ``action x y w h`` (detected per line from which token is
numeric). Boxes are converted to ``x1 y1 x2 y2``. Group labels are normalised to
underscores (the raw data mixes ``l-pass``/``l_set``), the raw label is kept too.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from vbghost.config import find_raw_root

GROUP_ACTIVITIES: tuple[str, ...] = (
    "l_set",
    "l_spike",
    "l_pass",
    "l_winpoint",
    "r_set",
    "r_spike",
    "r_pass",
    "r_winpoint",
)

CLIP_COLUMNS = ["vid", "clip", "group_activity", "group_activity_raw", "n_players"]
PLAYER_COLUMNS = ["vid", "clip", "player", "x1", "y1", "x2", "y2", "action"]


@dataclass(frozen=True)
class VideoAnnotations:
    clips: pd.DataFrame  # CLIP_COLUMNS
    players: pd.DataFrame  # PLAYER_COLUMNS


def normalize_group_activity(label: str) -> str:
    return label.strip().lower().replace("-", "_")


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _parse_player(tokens: list[str], where: str) -> tuple[float, float, float, float, str]:
    if _is_number(tokens[0]):  # x y w h action
        nums, action = tokens[:4], tokens[4]
    else:  # action x y w h
        nums, action = tokens[1:], tokens[0]
    try:
        x, y, w, h = (float(t) for t in nums)
    except ValueError as exc:
        raise ValueError(f"{where}: bad player box {tokens}") from exc
    return x, y, x + w, y + h, action.lower()


def parse_annotation_line(line: str, vid: int, where: str = "") -> tuple[dict, list[dict]]:
    """Parse one line into a clip record and its player records."""
    tokens = line.split()
    if len(tokens) < 2:
        raise ValueError(f"{where}: too few tokens")
    stem = tokens[0].rsplit(".", 1)[0]
    if not stem.isdigit():
        raise ValueError(f"{where}: bad frame token {tokens[0]!r}")
    clip = int(stem)
    rest = tokens[2:]
    if len(rest) % 5:
        raise ValueError(f"{where}: player tokens not a multiple of 5 ({len(rest)})")
    players = []
    for k in range(len(rest) // 5):
        x1, y1, x2, y2, action = _parse_player(rest[5 * k : 5 * k + 5], where)
        players.append(
            {"vid": vid, "clip": clip, "player": k, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
             "action": action}
        )
    record = {
        "vid": vid,
        "clip": clip,
        "group_activity": normalize_group_activity(tokens[1]),
        "group_activity_raw": tokens[1],
        "n_players": len(players),
    }
    return record, players


def parse_annotations_file(path: Path, vid: int) -> VideoAnnotations:
    path = Path(path)
    clips, players = [], []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            rec, pls = parse_annotation_line(line, vid, where=f"{path}:{lineno}")
            clips.append(rec)
            players.extend(pls)
    clip_df = pd.DataFrame(clips, columns=CLIP_COLUMNS).sort_values("clip", ignore_index=True)
    player_df = pd.DataFrame(players, columns=PLAYER_COLUMNS)
    return VideoAnnotations(clips=clip_df, players=player_df)


def video_ids(raw_root: Path | None = None) -> list[int]:
    root = Path(raw_root) if raw_root is not None else find_raw_root()
    return sorted(
        int(p.name) for p in root.iterdir()
        if p.is_dir() and p.name.isdigit() and (p / "annotations.txt").is_file()
    )


def load_video_annotations(vid: int, raw_root: Path | None = None) -> VideoAnnotations:
    root = Path(raw_root) if raw_root is not None else find_raw_root()
    path = root / str(int(vid)) / "annotations.txt"
    if not path.is_file():
        raise FileNotFoundError(f"No annotations.txt for vid={vid}: {path}")
    return parse_annotations_file(path, int(vid))


def load_all_annotations(raw_root: Path | None = None) -> VideoAnnotations:
    root = Path(raw_root) if raw_root is not None else find_raw_root()
    parts = [load_video_annotations(v, root) for v in video_ids(root)]
    if not parts:
        return VideoAnnotations(pd.DataFrame(columns=CLIP_COLUMNS),
                                pd.DataFrame(columns=PLAYER_COLUMNS))
    clips = pd.concat([p.clips for p in parts], ignore_index=True)
    players = pd.concat([p.players for p in parts], ignore_index=True)
    return VideoAnnotations(
        clips=clips.sort_values(["vid", "clip"], ignore_index=True),
        players=players.sort_values(["vid", "clip", "player"], ignore_index=True),
    )


def list_clips(raw_root: Path | None = None) -> pd.DataFrame:
    """All clips sorted by (vid, clip) with columns vid, clip, group_activity."""
    clips = load_all_annotations(raw_root).clips
    return clips[["vid", "clip", "group_activity"]].reset_index(drop=True)
