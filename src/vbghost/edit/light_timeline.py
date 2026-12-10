"""Light-theme storyboard renderer (``"style": "light"``).

The storyboard lists *shots* that tile [0, duration] and carry the visual content (footage
cards, finding cards) and *overlays* (eyebrows, headlines, text lines, pills) with their own time
spans, so a headline can persist across several shots. The pale gradient background and the
dithered orb are continuous; the orb glides between per-shot positions.

``LightTimeline.frame(t)`` returns uint8 BGR 1920x1080."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from vbghost.edit import light_style as ls
from vbghost.edit.orb import OrbState, draw_orb
from vbghost.edit.sources import CLIP_TITLE_FRAMES, clip_meta, clip_video_index, reader

SHOT_TYPES = {"empty", "cards", "finding"}
OVERLAY_KINDS = {"eyebrow", "headline", "line", "pill"}
MIN_SHOT_S = 3.0
MIN_TEXT_S = 4.5


# ------------------------------------------------------------------ sources
@lru_cache(maxsize=2)
def _raw_list(folder: str) -> tuple[str, ...]:
    files = sorted(Path(folder).glob("*.jpg"), key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f"no frames in {folder}")
    return tuple(str(p) for p in files)


@lru_cache(maxsize=160)
def _raw_frame(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


@lru_cache(maxsize=200)
def _clip_frame(clip_dir: str, variant: str, t: int) -> np.ndarray:
    """Overlay-clip frame for source frame t (caption bar cut off; CONTACT pill skipped)."""
    meta = clip_meta(clip_dir)
    c = int(meta["contact_index"])
    n_src = len(meta["frames"])
    t = int(min(max(t, 0), n_src - 1))
    if variant == "real" and t == c:
        t = c - 1
    cap = cv2.VideoCapture(str(Path(clip_dir) / f"{variant}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, clip_video_index(t, c))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {variant} frame {t} of {clip_dir}")
    bar = int(meta.get("caption_bar_px", 80))
    return f[: f.shape[0] - bar] if variant != "split" else f


def _r3d(path: str, f: float) -> np.ndarray:
    return reader(path).get(int(round(f)))


def _interp(keys: list, u: float) -> float:
    """Piecewise-linear interpolation over [[x, y], ...]."""
    xs = [float(k[0]) for k in keys]
    ys = [float(k[1]) for k in keys]
    return float(np.interp(u, xs, ys))


@dataclass(frozen=True)
class Shot:
    start: float
    end: float
    spec: dict

    @property
    def kind(self) -> str:
        return self.spec["type"]


@dataclass
class LightTimeline:
    root: Path
    board: dict
    shots: list[Shot] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path, root: Path) -> "LightTimeline":
        with open(path, encoding="utf-8") as f:
            board = json.load(f)
        tl = cls(root=root, board=board)
        tl.shots = [Shot(float(s["start"]), float(s["end"]), s) for s in board["shots"]]
        tl.validate()
        return tl

    # ---------------------------------------------------------------- validation
    def validate(self) -> None:
        dur = float(self.board["duration"])
        prev = 0.0
        for i, s in enumerate(self.shots):
            if s.kind not in SHOT_TYPES:
                raise ValueError(f"shot {i}: unknown type {s.kind!r}")
            if abs(s.start - prev) > 1e-6:
                raise ValueError(f"shot {i} starts at {s.start}, previous ended at {prev}")
            if s.end - s.start < MIN_SHOT_S - 1e-6:
                raise ValueError(f"shot {i} is shorter than {MIN_SHOT_S} s")
            if s.kind == "finding" and s.end - s.start < MIN_TEXT_S - 1e-6:
                raise ValueError(f"finding card {i} is on screen < {MIN_TEXT_S} s")
            prev = s.end
            for c in s.spec.get("cards", []):
                self._check_source(c["src"])
        if abs(prev - dur) > 1e-6:
            raise ValueError(f"shots end at {prev}, duration is {dur}")
        for o in self.board.get("overlays", []):
            if o["kind"] not in OVERLAY_KINDS:
                raise ValueError(f"unknown overlay kind {o['kind']!r}")
            if o["kind"] in ("headline", "line") and o["end"] - o["start"] < MIN_TEXT_S - 1e-6:
                raise ValueError(f"text overlay {o} is on screen < {MIN_TEXT_S} s")

    def _path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else self.root / q

    def _check_source(self, src: dict) -> None:
        k = src["kind"]
        if k == "raw":
            _raw_list(str(self._path(src["dir"])))
        elif k == "clip":
            if not (self._path(src["dir"]) / f"{src['variant']}.mp4").is_file():
                raise FileNotFoundError(self._path(src["dir"]) / f"{src['variant']}.mp4")
        elif k == "r3d":
            if not self._path(src["path"]).is_file():
                raise FileNotFoundError(self._path(src["path"]))
        elif k != "figure":
            raise ValueError(f"unknown source kind {k!r}")

    # ---------------------------------------------------------------- orb
    def orb_state(self, t: float) -> OrbState:
        i = self.shot_at(t)
        cur = OrbState(*self.shots[i].spec.get("orb", [1700, 540, 0, 0]))
        if i == 0:
            return cur
        prev = OrbState(*self.shots[i - 1].spec.get("orb", [1700, 540, 0, 0]))
        glide = float(self.board.get("orb_glide", 1.6))
        return prev.lerp(cur, ls.ease_in_out((t - self.shots[i].start) / glide))

    # ---------------------------------------------------------------- sources
    def source_image(self, src: dict, u: float) -> np.ndarray:
        """Float32 BGR source frame at shot-relative time u (s), src_rect applied."""
        k = src["kind"]
        if k == "figure":
            img = _figure(str(self._path(src["path"])), tuple(map(tuple, src.get("rows", []))))
            return img
        pos = _interp(src["map"], u) if "map" in src else float(src.get("frame", 0))
        if k == "r3d":
            img = _r3d(str(self._path(src["path"])), pos).astype(np.float32) / 255.0
        else:
            a, w = int(np.floor(pos)), pos - np.floor(pos)
            get = self._getter(src)
            img = get(a).astype(np.float32) / 255.0
            if w > 0.02 and src.get("blend", True):
                img = img * (1 - w) + get(a + 1).astype(np.float32) / 255.0 * w
        if "src_rect" in src:
            x0, y0, x1, y1 = src["src_rect"]
            img = img[y0:y1, x0:x1]
        return img

    def _getter(self, src: dict):
        if src["kind"] == "raw":
            files = _raw_list(str(self._path(src["dir"])))
            return lambda i: _raw_frame(files[int(min(max(i, 0), len(files) - 1))])
        d, v = str(self._path(src["dir"])), src["variant"]
        return lambda i: _clip_frame(d, v, i)

    # ---------------------------------------------------------------- shot content
    def draw_cards(self, frame: np.ndarray, shot: Shot, t: float, rise: bool) -> None:
        u = t - shot.start
        for c in shot.spec.get("cards", []):
            d = float(c.get("delay", 0.0))
            op, dy = ls.appear(t, shot.start + d, shot.end + 10, 0.8) if rise else (1.0, 0.0)
            if op <= 0:
                continue
            x, y, w, h = c["box"]
            y += dy
            src = c["src"]
            img = self.source_image(src, u)
            z = _interp(c["zoom"], u / (shot.end - shot.start)) if "zoom" in c else 1.0
            cx, cy = c.get("centre", [None, None])
            if c.get("fit") == "contain":  # letterbox: keep the whole source visible
                content = ls.fit_contain(img, int(w), int(h), c.get("fill", "white"))
            else:
                content = ls.fit_crop(img, int(w), int(h), cx, cy, z)
            ls.card(frame, x, y, int(w), int(h), op, r=int(c.get("radius", 20)), content=content)
            if "label" in c:
                ls.draw_text(frame, c["label"], x + 2, y - 36, "mono", 19, "muted", op, 0.18)
            if "marker" in c:
                self._marker(frame, c, img.shape, (x, y, w, h), z, t, shot)

    def _marker(self, frame, c, shape, box, z, t, shot) -> None:
        """Landing ring on the footage + leader line to a white readout pill."""
        mk = c["marker"]
        op, _ = ls.appear(t, shot.start + float(mk.get("delay", 0.8)), shot.end + 10, 0.8)
        if op <= 0:
            return
        ih, iw = shape[:2]
        x, y, w, h = box
        asp = w / h
        cw, ch = (iw, iw / asp) if iw / ih < asp else (ih * asp, ih)
        cw, ch = cw / z, ch / z
        cx, cy = c.get("centre", [iw / 2, ih / 2])
        x0 = min(max(cx - cw / 2, 0), iw - cw)
        y0 = min(max(cy - ch / 2, 0), ih - ch)
        sx, sy = mk["src_xy"]
        px = x + (sx - x0) * w / cw
        py = y + (sy - y0) * h / ch
        px_, py_ = mk["pill_xy"]
        line = np.zeros(frame.shape[:2], np.uint8)
        ring = np.zeros(frame.shape[:2], np.uint8)
        ex, ey = px_ + 30, py_ + 80
        cv2.line(line, (int(px * 4), int(py * 4)), (int(ex * 4), int(ey * 4)), 255, 3,
                 cv2.LINE_AA, shift=2)
        cv2.circle(ring, (int(px * 4), int(py * 4)), 30 * 4, 255, 4, cv2.LINE_AA, shift=2)
        ls.blend_alpha(frame, line.astype(np.float32) / 255.0, ls.bgr("white"), 0, 0, op)
        ls.blend_alpha(frame, ring.astype(np.float32) / 255.0, ls.bgr("white"), 0, 0, op)
        ls.pill(frame, px_, py_, mk["label"], mk["value"], op, int(mk.get("size", 34)))

    def draw_finding(self, frame: np.ndarray, shot: Shot, t: float, rise: bool) -> None:
        sp = shot.spec
        x, y, w, h = sp["box"]
        op, dy = ls.appear(t, shot.start, shot.end + 10, 0.8) if rise else (1.0, 0.0)
        y += dy
        ls.card(frame, x, y, w, h, op)
        ry = y + 56
        size = int(sp.get("row_size", 34))
        for j, row in enumerate(sp["rows"]):
            o2, d2 = ls.appear(t, shot.start + 0.35 + 0.45 * j, shot.end + 10, 0.7) \
                if rise else (1.0, 0.0)
            o2 *= op
            done = row["mark"] == "x"
            ls.draw_text(frame, "[x]" if done else "[ ]", x + 56, ry + d2 + size * 0.2, "mono",
                         int(size * 0.9), "orange" if done else "faint", o2)
            ls.draw_text(frame, row["text"], x + 56 + size * 2.3, ry + d2, "body", size,
                         "navy" if done else "strike", o2, strike=not done)
            ry += size * 1.55
            if row.get("sub"):
                ls.draw_text(frame, row["sub"], x + 56 + size * 2.3, ry + d2 - size * 0.25,
                             "body", int(size * 0.8), "muted", o2)
                ry += size * 1.25
            ry += size * 0.45
        o3, d3 = ls.appear(t, shot.start + 0.4 + 0.45 * len(sp["rows"]), shot.end + 10, 0.8) \
            if rise else (1.0, 0.0)
        o3 *= op
        if "figure" in sp:
            fg = sp["figure"]
            img = _figure(str(self._path(fg["path"])), tuple(map(tuple, fg.get("rows", []))))
            fw = int(fg["width"])
            fh = int(round(img.shape[0] * fw / img.shape[1]))
            fimg = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA)
            fx = x + (w - fw) / 2
            fy = ry + 10 + d3
            _paste(frame, fimg, int(fx), int(fy), o3)
        if "bars" in sp:
            self._bars(frame, sp["bars"], x + 56 + size * 2.3, ry + 20 + d3, o3, t - shot.start)

    def _bars(self, frame, bars: list, x: float, y: float, op: float, u: float) -> None:
        """Horizontal share bars: [{label, value (0..1), colour}], grow in over 1.2 s."""
        full = 900.0
        grow = ls.ease_out((u - 1.3) / 1.2)
        for j, b in enumerate(bars):
            yy = y + j * 92
            ls.draw_text(frame, b["label"], x, yy, "mono", 19, "muted", op, 0.18)
            bw = max(full * float(b["value"]) * grow, 1.0)
            m = ls.round_mask(int(full), 22, 11)
            ls.blend_alpha(frame, m, ls.bgr("panel"), int(x), int(yy + 32), op)
            mb = ls.round_mask(int(bw), 22, min(11, max(int(bw) // 2, 1)))
            ls.blend_alpha(frame, mb, ls.bgr(b.get("colour", "blue")), int(x), int(yy + 32), op)
            ls.draw_text(frame, b["text"], x + full + 30, yy + 18, "head", 36,
                         b.get("colour", "blue"), op)

    def content(self, i: int, t: float, rise: bool) -> np.ndarray:
        shot = self.shots[i]
        t = min(max(t, shot.start), shot.end - 1e-4)
        f = np.zeros((ls.H, ls.W, 3), np.float32)
        f[:] = self._bg_at  # background + orb, prepared once per frame
        if shot.kind == "cards":
            self.draw_cards(f, shot, t, rise)
        elif shot.kind == "finding":
            self.draw_finding(f, shot, t, rise)
        return f

    def shot_at(self, t: float) -> int:
        for i, s in enumerate(self.shots):
            if s.start <= t < s.end:
                return i
        return len(self.shots) - 1

    # ---------------------------------------------------------------- overlays
    def overlays(self, frame: np.ndarray, t: float) -> None:
        for o in self.board.get("overlays", []):
            s, e = float(o["start"]), float(o["end"])
            op, dy = ls.appear(t, s, e, float(o.get("t_in", 0.8)), float(o.get("t_out", 0.45)))
            if op <= 0:
                continue
            k = o["kind"]
            x, y = float(o["x"]), float(o["y"]) + dy
            if k == "eyebrow":
                ls.eyebrow(frame, o["text"], x, y, op)
            elif k == "headline":
                size = int(o.get("size", 96))
                cols = o.get("colours", ["navy", "blue"])
                for j, line in enumerate(o["lines"]):
                    ls.draw_text(frame, line, x, y + j * size * float(o.get("lh", 1.2)),
                                 o.get("font", "head"), size, cols[j % len(cols)], op)
            elif k == "line":
                ls.draw_text(frame, o["text"], x, y, o.get("font", "body"), int(o.get("size", 30)),
                             o.get("colour", "muted"), op, float(o.get("tracking", 0.0)))
            elif k == "pill":
                ls.pill(frame, x, y, o["label"], o["value"], op, int(o.get("size", 30)))

    # ---------------------------------------------------------------- frame
    def frame(self, t: float) -> np.ndarray:
        bg = ls.background().copy()
        draw_orb(bg, self.orb_state(t), t)
        self._bg_at = bg
        i = self.shot_at(t)
        shot = self.shots[i]
        mode = shot.spec.get("in", "rise")
        xf = float(shot.spec.get("xf", 0.5))
        if mode == "fade" and i > 0 and t < shot.start + xf:
            e = ls.ease_in_out((t - shot.start) / xf)
            img = self.content(i - 1, t, False) * (1 - e) + self.content(i, t, False) * e
        else:
            img = self.content(i, t, mode == "rise")
            if mode == "rise" and i > 0 and t < shot.start + 0.45:
                # previous content fades out under the entering one
                e = ls.ease_in_out((t - shot.start) / 0.45)
                img = self.content(i - 1, t, False) * (1 - e) + img * e
        self.overlays(img, t)
        dur = float(self.board["duration"])
        fi, fo = float(self.board.get("video_fade_in", 0)), float(self.board.get("video_fade_out", 0))
        g = 1.0
        if fi > 0 and t < fi:
            g = ls.ease_in_out(t / fi)
        if fo > 0 and t > dur - fo:
            g = min(g, ls.ease_in_out((dur - t) / fo))
        if g < 1.0:  # fade to/from the clean background, not to black
            img = ls.background() * (1 - g) + img * g
        return ls.finish(img)


@lru_cache(maxsize=8)
def _figure(path: str, rows: tuple[tuple[int, int], ...]) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if rows:
        img = np.vstack([img[a:b] for a, b in rows])
    out = img.astype(np.float32) / 255.0
    out.setflags(write=False)
    return out


def _paste(frame: np.ndarray, img: np.ndarray, x: int, y: int, op: float) -> None:
    h, w = img.shape[:2]
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, fw), min(y + h, fh)
    if x1 <= x0 or y1 <= y0 or op <= 0.003:
        return
    reg = frame[y0:y1, x0:x1]
    reg *= 1 - op
    reg += img[y0 - y:y1 - y, x0 - x:x1 - x] * op


__all__ = ["LightTimeline", "CLIP_TITLE_FRAMES"]
