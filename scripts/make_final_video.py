"""Edit the finished 60-second video from the rendered assets, driven by a storyboard JSON.

    .venv\\Scripts\\python.exe scripts\\make_final_video.py [--storyboard paper\\video\\storyboard.json]
        [--stills 0,4.5,12] [--check-only] [--analyse-music] [--work <dir>]

Frames are composed in Python (OpenCV/PIL), piped as raw BGR to ffmpeg (libx264, yuv420p,
30 fps) together with the trimmed, faded, loudness-normalised music section (AAC). Afterwards
the output is verified (duration, audio stream, loudness), a frame every 4 s is exported for
inspection and a contact sheet PNG is written (``sheet_frames`` in the storyboard).
Storyboards with ``"style": "light"`` use the light editorial renderer (light_timeline).
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from vbghost.edit import audio
from vbghost.edit.light_timeline import LightTimeline
from vbghost.edit.timeline import Timeline

log = logging.getLogger("make_final_video")
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORK = Path("D:/Data/vball-ghost-defender/derived/final_video")


def render(tl: Timeline, out: Path, wav: Path | None) -> None:
    fps = int(tl.board["fps"])
    w, h = tl.board["size"]
    dur = float(tl.board["duration"])
    n = int(round(dur * fps))
    cmd = [audio.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if wav is not None:
        cmd += ["-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k",
                "-ar", "48000"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-r", str(fps), "-t", f"{dur:.3f}", "-movflags", "+faststart",
            str(out)]
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        for i in range(n):
            frame = tl.frame(i / fps)
            if frame.shape[:2] != (h, w):
                raise RuntimeError(f"frame {i} has shape {frame.shape}")
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            if i % 150 == 0:
                log.info("frame %d/%d  (%.1f s elapsed)", i, n, time.time() - t0)
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with {rc}")
    log.info("encoded %d frames in %.0f s -> %s", n, time.time() - t0, out)


def probe(path: Path) -> dict:
    """Duration and stream summary via `ffmpeg -i` (no ffprobe in imageio-ffmpeg)."""
    err = subprocess.run([audio.ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace").stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None
    cap = cv2.VideoCapture(str(path))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    streams = re.findall(r"Stream #\S+: (Video|Audio): ([^\n]+)", err)
    return {"duration": dur, "frames": nf, "fps": fps, "size": size,
            "video": [s[1] for s in streams if s[0] == "Video"],
            "audio": [s[1] for s in streams if s[0] == "Audio"]}


def grab(path: Path, times: list[float]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, f = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame at {t:.2f} s")
        out.append(f)
    cap.release()
    return out


def contact_sheet(frames: list[np.ndarray], labels: list[str], cols: int = 3,
                  width: int = 640, border: tuple[int, int, int] = (13, 9, 7)) -> np.ndarray:
    tiles = []
    for f, lab in zip(frames, labels):
        h = int(round(f.shape[0] * width / f.shape[1]))
        t = cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)
        cv2.putText(t, lab, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 170, 180), 1,
                    cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=border))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], border))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def verify(tl: Timeline, out: Path, work: Path) -> bool:
    info = probe(out)
    log.info("probe: %s", info)
    dur = float(tl.board["duration"])
    ok = info["duration"] is not None and abs(info["duration"] - dur) <= 0.05
    ok &= info["frames"] == int(round(dur * tl.board["fps"])) and bool(info["audio"])
    ok &= info["size"] == tuple(tl.board["size"])
    loud = audio.measure_lufs(out)
    log.info("loudness: %s", loud)
    times = [min(i * 4.0 + 2.0, dur - 0.1) for i in range(int(dur // 4))]
    frames = grab(out, times)
    shots = work / "check"
    shots.mkdir(parents=True, exist_ok=True)
    for t, f in zip(times, frames):
        cv2.imwrite(str(shots / f"t{t:05.1f}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if f.mean() < 4:
            log.warning("near-black frame at %.1f s", t)
            ok = False
    sheet_times = tl.board.get("sheet_frames", [1.6, 15.5, 27.0, 39.0, 49.5, 58.2])
    light = tl.board.get("style") == "light"
    cols = 4 if len(sheet_times) == 8 else 3
    sheet = contact_sheet(grab(out, sheet_times), [f"{t:.1f} s" for t in sheet_times], cols,
                          480 if cols == 4 else 640, (236, 229, 222) if light else (13, 9, 7))
    sheet_path = ROOT / tl.board["sheet"]
    cv2.imwrite(str(sheet_path), sheet)
    log.info("check frames in %s; contact sheet %s; verdict %s", shots, sheet_path,
             "OK" if ok else "FAILED")
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--storyboard", type=Path, default=ROOT / "paper/video/storyboard.json")
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--stills", type=str, default="",
                    help="comma-separated times: write composed stills only (no encode)")
    ap.add_argument("--check-only", action="store_true", help="verify an existing output")
    ap.add_argument("--analyse-music", action="store_true", help="print tempo / drop estimate")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with open(args.storyboard, encoding="utf-8") as f:
        style = json.load(f).get("style", "dark")
    tl = (LightTimeline if style == "light" else Timeline).load(args.storyboard, ROOT)
    music = tl.board["music"]
    out = ROOT / tl.board["output"]
    if args.analyse_music:
        b = audio.analyse(Path(music["path"]))
        log.info("tempo %.2f BPM (felt %.2f), beat phase %.3f s, bar %.3f s, drop ~%.2f s",
                 b.bpm, b.bpm / 2, b.phase, b.bar_s, b.drop_s)
        return 0
    if args.stills:
        d = args.work / "stills"
        d.mkdir(parents=True, exist_ok=True)
        for s in args.stills.split(","):
            t = float(s)
            cv2.imwrite(str(d / f"s{t:05.2f}.jpg"), tl.frame(t), [cv2.IMWRITE_JPEG_QUALITY, 92])
        log.info("stills in %s", d)
        return 0
    if not args.check_only:
        wav = args.work / "music_section.wav"
        rep = audio.music_section(Path(music["path"]), wav, float(music["start"]),
                                  float(tl.board["duration"]), float(music["fade_in"]),
                                  float(music["fade_out"]), float(music["lufs"]))
        log.info("music %.2f-%.2f s: output I=%s LUFS, TP=%s dBTP", music["start"],
                 music["start"] + tl.board["duration"], rep.get("output_i"), rep.get("output_tp"))
        render(tl, out, wav)
    return 0 if verify(tl, out, args.work) else 1


if __name__ == "__main__":
    sys.exit(main())
