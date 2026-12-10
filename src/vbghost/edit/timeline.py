"""Storyboard -> frames. The storyboard (JSON) lists shots (footage or cards, each with a time
span, a source range and an entrance transition) and overlays (titles, lower thirds, captions,
gap labels). ``Timeline.frame(t)`` composes the frame at time t as uint8 BGR 1920x1080."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vbghost.edit import cards, lower_thirds as lt
from vbghost.edit.sources import clip_frame, clip_meta, r3d_frame, reader
from vbghost.edit.sprites import H, W, ease_in_out, finish, scrim

SHOT_TYPES = {"clip", "r3d", "card", "closing"}
OVERLAY_KINDS = {"lower", "caption", "top_caption", "title", "tag", "gap"}


@dataclass(frozen=True)
class Shot:
    start: float
    end: float
    spec: dict

    @property
    def kind(self) -> str:
        return self.spec["type"]


@dataclass
class Timeline:
    root: Path
    board: dict
    shots: list[Shot] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path, root: Path) -> "Timeline":
        with open(path, encoding="utf-8") as f:
            board = json.load(f)
        tl = cls(root=root, board=board)
        tl.shots = [Shot(float(s["start"]), float(s["end"]), s) for s in board["shots"]]
        tl.validate()
        return tl

    # ---------------------------------------------------------------- validation
    def validate(self) -> None:
        dur = float(self.board["duration"])
        prev_end = 0.0
        for i, s in enumerate(self.shots):
            if s.kind not in SHOT_TYPES:
                raise ValueError(f"shot {i}: unknown type {s.kind!r}")
            if abs(s.start - prev_end) > 1e-6:
                raise ValueError(f"shot {i} starts at {s.start}, previous ended at {prev_end}")
            if s.end <= s.start:
                raise ValueError(f"shot {i}: empty span")
            prev_end = s.end
            if s.kind == "clip" and not (self.clip_dir(s.spec["id"]) / "positions.json").is_file():
                raise FileNotFoundError(self.clip_dir(s.spec["id"]))
            if s.kind == "r3d":
                p = self.r3d_dir(s.spec["id"]) / f"{s.spec['variant']}.mp4"
                if not p.is_file():
                    raise FileNotFoundError(p)
        if abs(prev_end - dur) > 1e-6:
            raise ValueError(f"shots end at {prev_end}, storyboard duration is {dur}")
        for o in self.board.get("overlays", []):
            if o["kind"] not in OVERLAY_KINDS:
                raise ValueError(f"unknown overlay kind {o['kind']!r}")
            if o["kind"] != "gap" and o["end"] - o["start"] < 1.5 - 1e-6:
                raise ValueError(f"overlay {o} is on screen < 1.5 s")

    # ---------------------------------------------------------------- paths
    def clip_dir(self, cid: str) -> Path:
        return self.root / self.board["paths"]["clips"] / cid

    def r3d_dir(self, cid: str) -> Path:
        return self.root / self.board["paths"]["replay3d"] / cid

    def match_name(self, cid: str) -> str:
        vid = cid.split("_")[0]
        return self.board.get("matches", {}).get(vid, f"Match {vid}")

    # ---------------------------------------------------------------- shots
    def _source_pos(self, shot: Shot, t: float) -> float:
        sp = shot.spec
        a, b = sp.get("t", sp.get("f", [0, 0]))
        play = float(sp.get("play", shot.end - shot.start))
        u = min(max((t - shot.start) / play, 0.0), 1.0)
        return a + (b - a) * u

    def _footage(self, shot: Shot, t: float) -> np.ndarray:
        sp = shot.spec
        pos = self._source_pos(shot, t)
        if shot.kind == "clip":
            img = clip_frame(self.clip_dir(sp["id"]), sp["variant"], pos)
        else:
            img = r3d_frame(self.r3d_dir(sp["id"]), sp["variant"], pos)
        z0, z1 = sp.get("zoom", [1.0, 1.0])
        u = min(max((t - shot.start) / (shot.end - shot.start), 0.0), 1.0)
        z = z0 + (z1 - z0) * ease_in_out(u)
        if abs(z - 1.0) > 1e-3:
            cx, cy = sp.get("zoom_centre", [W / 2, H / 2])
            m = np.float32([[z, 0, (1 - z) * cx], [0, z, (1 - z) * cy]])
            img = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT)
        for k in sp.get("scrim", []):
            img = img * scrim(k)
        return img

    def render_shot(self, i: int, t: float) -> np.ndarray:
        shot = self.shots[i]
        t = min(max(t, shot.start), shot.end - 1e-4)
        if shot.kind in ("clip", "r3d"):
            return self._footage(shot, t)
        if shot.kind == "card":
            return cards.finding_card(t - shot.start, shot.spec["card"], self.root)
        return cards.closing_card(t - shot.start, shot.spec["card"])

    def shot_at(self, t: float) -> int:
        for i, s in enumerate(self.shots):
            if s.start <= t < s.end:
                return i
        return len(self.shots) - 1

    def base(self, t: float) -> np.ndarray:
        i = self.shot_at(t)
        shot = self.shots[i]
        cur = self.render_shot(i, t)
        mode = shot.spec.get("in", "cut")
        xf = float(shot.spec.get("xf", 0.25))
        if i == 0 or mode == "cut" or t >= shot.start + xf:
            return cur
        e = ease_in_out((t - shot.start) / xf)
        prev = self.render_shot(i - 1, t)
        if mode == "fade":
            return prev * (1 - e) + cur * e
        if mode == "slide":  # new shot pushes in from the right
            off = int(round((1 - e) * W))
            shift = int(round(e * W * 0.35))
            out = np.empty_like(cur)
            out[:, off:] = cur[:, : W - off]
            if off:
                out[:, :off] = prev[:, shift:shift + off] * (1 - 0.6 * e)
            return out
        raise ValueError(f"unknown transition {mode!r}")

    # ---------------------------------------------------------------- overlays
    def _gap_xy(self, cid: str) -> tuple[tuple[float, float], float, str]:
        d = self.clip_dir(cid)
        meta = clip_meta(str(d))
        a = int(meta["arrival_index"])
        bx, by = meta["frames"][a]["ball_px"]
        width = reader(str(d / "ghost.mp4")).cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        s = W / float(width)
        gain = meta["caption"]["gain"]
        digger = gain.split("nearest digger ")[1][0] if "nearest digger " in gain else "?"
        return (bx * s, by * s), float(meta["gap_m"][0]), digger

    def overlays(self, frame: np.ndarray, t: float) -> None:
        for o in self.board.get("overlays", []):
            s, e = float(o["start"]), float(o["end"])
            if not (s <= t < e):
                continue
            k = o["kind"]
            if k == "lower":
                l1 = o.get("line1") or self.match_name(o["clip"])
                lt.lower_third(frame, t, s, e, l1, o.get("line2", ""), o.get("colour", "accent"))
            elif k == "caption":
                lt.caption(frame, t, s, e, o["lines"], o.get("colour", "text"),
                           int(o.get("size", 30)), o.get("align", "right"))
            elif k == "top_caption":
                lt.top_caption(frame, t, s, e, o["lines"], o.get("colour", "text"),
                               int(o.get("size", 30)))
            elif k == "title":
                lt.title(frame, t, s, e, o["lines"], o.get("sizes"), o.get("colours"),
                         bool(o.get("dim", True)), int(o.get("y", 470)))
            elif k == "tag":
                lt.section_tag(frame, t, s, e, o["text"])
            elif k == "gap":
                xy, gap, dig = self._gap_xy(o["clip"])
                lt.gap_label(frame, t, s, e, xy, gap, dig)

    def frame(self, t: float) -> np.ndarray:
        img = np.ascontiguousarray(self.base(t), dtype=np.float32)
        if not img.flags.writeable:
            img = img.copy()
        self.overlays(img, t)
        dur = float(self.board["duration"])
        fade_in = float(self.board.get("video_fade_in", 0.0))
        fade_out = float(self.board.get("video_fade_out", 0.0))
        g = 1.0
        if fade_in > 0 and t < fade_in:
            g = ease_in_out(t / fade_in)
        if fade_out > 0 and t > dur - fade_out:
            g = min(g, ease_in_out((dur - t) / fade_out))
        if g < 1.0:
            img *= g
        return finish(img)
