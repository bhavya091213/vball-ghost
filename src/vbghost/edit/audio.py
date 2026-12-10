"""Music bed: tempo / downbeat estimate and the trimmed, faded, loudness-normalised section.

Uses only ffmpeg (from imageio-ffmpeg) and numpy/scipy."""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 22050
HOP = 512


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_mono(path: Path, sr: int = SR) -> np.ndarray:
    """Decode any audio file to mono float32 at ``sr``."""
    if not path.is_file():
        raise FileNotFoundError(path)
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
           "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


@dataclass(frozen=True)
class BeatInfo:
    bpm: float  # dominant pulse (may be double-time of the felt tempo)
    phase: float  # time (s) of a beat on the grid
    bar_s: float  # bar length used for snapping (8 pulses = 4 half-time beats)
    drop_s: float  # first strong low-end onset after a quiet stretch


def spectral_flux(x: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(x, 2048)[::HOP]
    spec = np.log1p(np.abs(np.fft.rfft(frames * np.hanning(2048), axis=1)) * 10)
    flux = np.r_[0.0, np.maximum(0, np.diff(spec, axis=0)).sum(1)]
    fr = SR / HOP
    k = int(fr)
    return np.maximum(flux - np.convolve(flux, np.ones(k) / k, "same"), 0)


def analyse(path: Path, t_from: float = 12.0, t_to: float = 80.0) -> BeatInfo:
    """Comb-filter tempo (60-180 BPM, 0.05 BPM steps) and beat phase on [t_from, t_to]."""
    x = decode_mono(path)
    o = spectral_flux(x)
    t = np.arange(len(o)) / (SR / HOP)
    m = (t > t_from) & (t < t_to)
    tt, oo = t[m], o[m]
    bpms = np.arange(60.0, 180.0, 0.05)
    score = [np.abs((oo * np.exp(-2j * np.pi * b / 60 * tt)).sum()) for b in bpms]
    bpm = float(bpms[int(np.argmax(score))])
    w = 2 * np.pi * bpm / 60
    phase = float((np.angle((oo * np.exp(-1j * w * tt)).sum()) / w) % (60 / bpm))
    lo = np.abs(sosfilt(butter(4, 150, fs=SR, output="sos"), x))
    env = np.convolve(lo, np.ones(220) / 220, "same")[::220]  # 10 ms
    te = np.arange(len(env)) * 0.01
    quiet = np.convolve(env < 0.02, np.ones(50), "same") >= 45  # >= 0.45 s near-silent low end
    jump = np.r_[0, np.diff(env)]
    cand = [i for i in range(1, len(env)) if quiet[max(i - 30, 0)] and jump[i] > 0.01
            and te[i] > 5]
    drop = float(te[cand[0]]) if cand else t_from
    return BeatInfo(bpm, phase, 8 * 60 / bpm, drop)


def _loudnorm_measure(ff: str, src: Path, chain: str, lufs: float) -> dict:
    cmd = [ff, "-hide_banner", "-nostats", "-i", str(src), "-af",
           f"{chain},loudnorm=I={lufs}:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"]
    err = subprocess.run(cmd, check=True, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    blob = re.findall(r"\{[^{}]*\}", err, re.S)
    if not blob:
        raise RuntimeError("loudnorm measurement failed:\n" + err[-2000:])
    return json.loads(blob[-1])


def music_section(src: Path, out_wav: Path, start: float, duration: float, fade_in: float,
                  fade_out: float, lufs: float = -16.0) -> dict:
    """Write the faded, two-pass loudness-normalised music section (48 kHz stereo WAV).

    Returns the second-pass loudnorm report (output integrated loudness / true peak)."""
    ff = ffmpeg_exe()
    chain = (f"atrim=start={start:.3f}:duration={duration:.3f},asetpts=PTS-STARTPTS,"
             f"afade=t=in:st=0:d={fade_in},afade=t=out:st={duration - fade_out:.3f}:d={fade_out}")
    m = _loudnorm_measure(ff, src, chain, lufs)
    ln = (f"loudnorm=I={lufs}:TP=-1.5:LRA=11:measured_I={m['input_i']}:"
          f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
          f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true:"
          "print_format=json")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, "-hide_banner", "-nostats", "-y", "-i", str(src), "-af",
           f"{chain},{ln},aresample=48000,alimiter=limit=0.89:level=false,"
           f"atrim=duration={duration:.3f}", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)]
    err = subprocess.run(cmd, check=True, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    blob = re.findall(r"\{[^{}]*\}", err, re.S)
    return json.loads(blob[-1]) if blob else {}


def measure_lufs(path: Path) -> dict:
    """Integrated loudness / true peak of a finished file (ebur128)."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostats", "-i", str(path), "-af",
           "ebur128=peak=true", "-f", "null", "-"]
    err = subprocess.run(cmd, check=True, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stderr
    i = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
    pk = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", err)
    return {"I": float(i[-1]) if i else None, "true_peak": float(pk[-1]) if pk else None}
