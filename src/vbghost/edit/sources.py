"""Frame sources for the editor: overlay clips (real / ghost / split) and 3-D replay renders.

Every source returns float32 BGR frames (0..1) at 1920x1080 with the renderer's own captions
cropped or masked away. Readers are sequential (cheap for monotone access, seeks otherwise)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from vbghost.edit.sprites import H, W, dark_bg

CLIP_TITLE_FRAMES = 15  # title card frames at the head of each clip variant
CLIP_FREEZE = 10  # frames written for the contact frame


class SeqReader:
    """Sequential video reader that keeps its position and the last decoded frame."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(path)
        self.path = path
        self.cap = cv2.VideoCapture(str(path))
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.pos = -1
        self.last: np.ndarray | None = None

    def get(self, idx: int) -> np.ndarray:
        idx = int(min(max(idx, 0), self.n - 1))
        if idx == self.pos and self.last is not None:
            return self.last
        if idx < self.pos or idx > self.pos + 30:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self.pos = idx - 1
        frame = self.last
        while self.pos < idx:
            ok, f = self.cap.read()
            if not ok:
                break
            frame = f
            self.pos += 1
        if frame is None:
            raise RuntimeError(f"cannot decode frame {idx} of {self.path}")
        self.last = frame
        return frame


@lru_cache(maxsize=64)
def reader(path: str) -> SeqReader:
    return SeqReader(Path(path))


@lru_cache(maxsize=16)
def clip_meta(clip_dir: str) -> dict:
    """positions.json of an overlay clip (contact / arrival indices, gaps, captions)."""
    with open(Path(clip_dir) / "positions.json", encoding="utf-8") as f:
        return json.load(f)


def clip_video_index(t: int, contact: int) -> int:
    """Frame index in real/ghost/split.mp4 for source frame t (skips title + freeze)."""
    if t <= contact:
        return CLIP_TITLE_FRAMES + t
    return CLIP_TITLE_FRAMES + t + CLIP_FREEZE - 1


def _to_float(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) * (1.0 / 255.0)


def clip_frame(clip_dir: Path, variant: str, t: float) -> np.ndarray:
    """Overlay clip frame for (fractional) source frame t; caption bar removed."""
    meta = clip_meta(str(clip_dir))
    c = int(meta["contact_index"])
    ti = int(round(t))
    if variant == "real" and ti == c:
        ti = c - 1  # the contact frame of real.mp4 carries a CONTACT pill; skip the flash
    raw = reader(str(clip_dir / f"{variant}.mp4")).get(clip_video_index(ti, c))
    bar = int(meta.get("caption_bar_px", 80))
    if variant == "split":
        body = raw[: raw.shape[0] - bar]
        out = dark_bg().copy()
        y0 = (H - body.shape[0]) // 2
        out[y0:y0 + body.shape[0]] = _to_float(body)
        return out
    body = raw[: raw.shape[0] - bar]
    if body.shape[1] != W or body.shape[0] != H:
        body = cv2.resize(body, (W, H), interpolation=cv2.INTER_CUBIC)
    return _to_float(body)


@lru_cache(maxsize=8)
def _vmask(kind: str) -> np.ndarray:
    """Vertical keep-mask (H x 1 x 1) hiding the replay renderer's header/footer text."""
    y = np.arange(H, dtype=np.float32)

    def ramp(a: float, b: float) -> np.ndarray:  # 0 before a, 1 after b
        return np.clip((y - a) / (b - a), 0, 1)

    if kind == "view":  # header (title, subtitle, disclaimer) + footer legend / notes
        m = ramp(105, 150) * (1 - ramp(930, 965))
    elif kind == "sbs":  # side-by-side: keep only the two panels
        m = ramp(262, 268) * (1 - ramp(812, 818))
    elif kind == "pass":  # "WHAT THE MODEL SEES / ..." header strip
        m = ramp(92, 120)
    else:
        raise ValueError(kind)
    m = m[:, None, None].astype(np.float32)
    m.setflags(write=False)
    return m


R3D_MASK = {"side_by_side": "sbs", "pass_pose": "pass", "pass_court": "pass",
            "pass_tactical": "pass"}


def r3d_frame(r3d_dir: Path, variant: str, f: float) -> np.ndarray:
    """3-D replay frame with the renderer's text (incl. the stale footer) masked to the
    background."""
    raw = reader(str(r3d_dir / f"{variant}.mp4")).get(int(round(f)))
    if raw.shape[:2] != (H, W):
        raw = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
    m = _vmask(R3D_MASK.get(variant, "view"))
    return _to_float(raw) * m + dark_bg() * (1.0 - m)


def r3d_length(r3d_dir: Path, variant: str) -> int:
    return reader(str(r3d_dir / f"{variant}.mp4")).n
