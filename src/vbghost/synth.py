"""Synthetic ``samples.parquet`` generator with a KNOWN ground truth.

Generative story (canonical defending frame, metres; see docs/pipeline-contract.md):

1. Attack location: zone 4 (att_w ~ 8, the defenders' right), zone 3 (~4.5), zone 2 (~1)
   at ``att_d ~ -0.8``, or a back-row attack at ``att_d ~ -3.5``.
2. A latent intent (line / cross) depends on zone and lateral approach velocity; the pose
   cue ``att_sh_hip_twist`` is a noisy readout of it (cross = more twist).
3. Arrival point: an intent-dependent mixture of line, cross and tip components. A block
   cone shadows part of the court: arrivals whose line from the attacker crosses the net
   inside the block span are blocked with probability ``BLOCK_STOP``.
4. Diggers stand on a zone-dependent perimeter template plus a per-video team offset and
   individual noise; they do NOT know the intent, so better positions exist.
5. Dig probability is a noisy-OR over all non-blocking defenders with the reach kernel
   ``logit q = a + r * (b + c * F0 / flight)`` (TRUE_KERNEL) plus a leak term.
6. Label noise, approximate/missing arrival labels and missing feature columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

F0 = 15.0  # reference flight time (frames) in the reach-kernel parametrisation


@dataclass(frozen=True)
class TrueKernel:
    a: float = 2.2
    b: float = -1.1
    c: float = -0.6
    leak: float = 0.03


TRUE_KERNEL = TrueKernel()
BLOCK_STOP = 0.45
LABEL_FLIP = 0.04
ZONES = ("z4", "z3", "z2", "back")
ZONE_P = (0.38, 0.17, 0.25, 0.20)
_ZONE_W = {"z4": 8.0, "z3": 4.5, "z2": 1.0, "back": 4.5}
# digger template (d, w) for L, M, R per zone, before team offset / noise
_TEMPLATE = {
    "z4": ((5.0, 1.2), (7.6, 4.8), (5.5, 7.8)),
    "z3": ((5.2, 1.3), (7.4, 4.5), (5.2, 7.7)),
    "z2": ((5.5, 1.2), (7.6, 4.2), (5.0, 7.8)),
    "back": ((5.8, 1.5), (7.0, 4.5), (5.8, 7.5)),
}


def kernel_q(r: np.ndarray, flight: np.ndarray, k: TrueKernel = TRUE_KERNEL) -> np.ndarray:
    """True single-defender reach probability."""
    z = k.a + r * (k.b + k.c * F0 / np.clip(flight, 4.0, 60.0))
    return 1.0 / (1.0 + np.exp(-z))


def _sample_arrival(rng: np.random.Generator, zone: str, att_w: float, intent_cross: bool,
                    ) -> tuple[float, float]:
    """Return a true arrival point (d, w) given zone and intent."""
    if zone == "back":
        return rng.normal(6.3, 1.4), att_w + rng.normal(0.0, 2.0)
    if zone == "z3":
        comp = rng.choice(3, p=(0.45, 0.43, 0.12))
        if comp == 2:
            return rng.normal(2.0, 0.7), att_w + rng.normal(0, 1.5)
        side = -1.0 if (comp == 0) == intent_cross else 1.0
        return rng.normal(5.0, 1.1), att_w + side * rng.normal(2.8, 0.7)
    p = (0.07, 0.81, 0.12) if intent_cross else (0.80, 0.08, 0.12)
    comp = rng.choice(3, p=p)
    sgn = 1.0 if att_w > 4.5 else -1.0  # +1 = attacker on defenders' right
    if comp == 0:  # line: down the attacker's sideline, deep
        return rng.normal(6.8, 1.0), att_w + rng.normal(0.0, 0.5) - sgn * 0.6
    if comp == 1:  # cross: diagonal to the opposite side
        return rng.normal(5.2, 1.1), (9.0 - att_w) + sgn * rng.normal(0.8, 0.7)
    return rng.normal(2.0, 0.7), att_w - sgn * rng.normal(1.2, 0.8)  # tip/roll


def _row(rng: np.random.Generator, vid: int, i: int, team_off: np.ndarray,
         label_flip: float = LABEL_FLIP, arr_noise: float = 1.0) -> dict:
    zone = ZONES[rng.choice(4, p=ZONE_P)]
    att_w = float(np.clip(_ZONE_W[zone] + rng.normal(0, 0.6 if zone != "back" else 1.3), 0, 9))
    att_d = rng.normal(-3.5, 0.4) if zone == "back" else rng.normal(-0.8, 0.3)
    toward_mid = np.sign(4.5 - att_w)
    att_vw = toward_mid * rng.normal(0.08, 0.06)
    att_vd = rng.normal(0.12, 0.04)
    lin = -0.3 + (0.9 if zone == "z4" else 0.0) + 10.0 * att_vw * toward_mid
    cross = bool(rng.random() < 1.0 / (1.0 + np.exp(-lin)))
    twist = (16.0 if cross else -8.0) + rng.normal(0, 7.0)

    n_block = int(rng.choice([1, 2, 3], p=(0.3, 0.55, 0.15)) if zone != "back" else rng.choice([0, 1, 2], p=(0.3, 0.5, 0.2)))
    block_w_mean = att_w + rng.normal(0.4 * np.sign(4.5 - att_w), 0.5)
    span = 0.0 if n_block == 0 else 0.9 * n_block + rng.normal(0, 0.15)

    arr_d, arr_w = _sample_arrival(rng, zone, att_w, cross)
    # where does the trajectory cross the net (d = 0)?
    t = -att_d / max(arr_d - att_d, 1e-3)
    w_net = att_w + t * (arr_w - att_w)
    blocked = n_block > 0 and abs(w_net - block_w_mean) < span / 2 and rng.random() < BLOCK_STOP
    if blocked:
        arr_d, arr_w = rng.normal(0.4, 0.2), w_net + rng.normal(0, 0.3)

    tmpl = np.array(_TEMPLATE[zone]) + team_off + rng.normal(0, 0.6, size=(3, 2))
    tmpl = tmpl[np.argsort(tmpl[:, 1])]
    tmpl = np.clip(tmpl, [0.5, 0.0], [9.0, 9.0])
    n_off = max(0, 3 - n_block)
    offs = np.column_stack([rng.normal(2.6, 0.5, n_off),
                            np.where(att_w > 4.5, rng.normal(2.0, 1.0, n_off), rng.normal(7.0, 1.0, n_off))])
    offs = offs[np.argsort(offs[:, 1])]

    flight = float(np.hypot(arr_d - att_d, arr_w - att_w) / max(rng.normal(0.55, 0.07), 0.3))
    in_court = 0 <= arr_d <= 9 and 0 <= arr_w <= 9
    if blocked:
        dug_true, outcome, role = False, "attack_error_or_block", "blocker"
    elif not in_court:
        dug_true, outcome, role = False, "attack_error_or_block", "none"
    else:
        pos = np.vstack([tmpl, offs]) if n_off else tmpl
        r = np.hypot(pos[:, 0] - arr_d, pos[:, 1] - arr_w)
        q = kernel_q(r, np.full_like(r, flight))
        p_dig = 1.0 - (1 - TRUE_KERNEL.leak) * np.prod(1 - q)
        dug_true = bool(rng.random() < p_dig)
        k = int(np.argmin(r))
        role = (("digL", "digM", "digR")[k] if k < 3 else "off") if dug_true else "none"
        outcome = "dug" if dug_true else "kill"
    dug = dug_true ^ bool(rng.random() < label_flip)
    touched = dug or blocked or bool(rng.random() < 0.08)

    u = rng.random()
    quality = "good" if u < 0.62 else ("approx" if u < 0.86 else "none")
    noise = arr_noise * {"good": 0.3, "approx": 0.8}.get(quality, np.nan)
    rec_d = arr_d + rng.normal(0, noise) if quality != "none" else np.nan
    rec_w = arr_w + rng.normal(0, noise) if quality != "none" else np.nan

    attack_from = "left" if rng.random() < 0.5 else "right"
    row: dict = {
        "vid": vid, "clip": 1000 + 10 * i, "attack_from": attack_from, "usable": True,
        "c": 20, "contact_method": "ball", "court_ok": True, "court_score": rng.uniform(0.6, 1.0),
        "roles_valid": True, "roles_reason": "ok", "n_def": 6, "n_att": 6, "img_w": 1280, "img_h": 720,
        "att_d": att_d, "att_w": att_w, "att_vd": att_vd, "att_vw": att_vw,
        "att_reach_rel": rng.normal(1.2, 0.1), "att_shoulder_ang": rng.normal(0, 15) + 0.4 * twist,
        "att_hip_ang": rng.normal(0, 12), "att_sh_hip_twist": twist, "att_torso_lean": rng.normal(10, 6),
        "att_arm_elbow_ang": rng.normal(150, 15), "att_arm_side": "R" if rng.random() < 0.85 else "L",
        "att_arm_abduction": rng.normal(160, 12), "att_pose_conf": rng.uniform(0.3, 0.95),
        "set_vx": rng.normal(0, 0.01), "set_vy": rng.normal(0.005, 0.005),
        "set_dw": (att_w - 4.5) * 0.5 + rng.normal(0, 0.6), "ball_c_x": rng.uniform(200, 1000),
        "ball_c_y": rng.uniform(100, 300), "post_vx": rng.normal(0, 0.02), "post_vy": rng.normal(0.01, 0.01),
        "n_block": n_block, "block_w_min": block_w_mean - span / 2 if n_block else np.nan,
        "block_w_max": block_w_mean + span / 2 if n_block else np.nan,
        "block_w_mean": block_w_mean if n_block else np.nan,
        "block_rel_w": block_w_mean - att_w if n_block else np.nan, "block_span": span if n_block else np.nan,
        "next_outcome": outcome, "next_gap": rng.integers(5, 30), "arr_idx": 20 + round(flight),
        "arr_reason": "synthetic", "arr_track_role": role, "arr_d": rec_d, "arr_w": rec_w,
        "arr_quality": quality, "flight_frames": float(round(flight)), "touched": touched,
        "dug": dug, "dug_strict": dug and outcome == "dug",
        "true_arr_d": arr_d, "true_arr_w": arr_w, "true_cross": cross, "true_blocked": blocked,
    }
    for k_, (d, w) in zip("LMR", tmpl):
        row |= {f"dig{k_}_d": d, f"dig{k_}_w": w, f"dig{k_}_d_m5": d + rng.normal(0, 0.3),
                f"dig{k_}_w_m5": w + rng.normal(0, 0.3), f"dig{k_}_speed": abs(rng.normal(0.05, 0.03)),
                f"dig{k_}_crouch": rng.normal(0.55, 0.05), f"dig{k_}_knee_ang": rng.normal(120, 15),
                f"dig{k_}_stance_w": rng.normal(1.3, 0.2), f"dig{k_}_wrist_rel_hip": rng.normal(0.1, 0.2),
                f"dig{k_}_hands_apart": rng.normal(1.0, 0.3), f"dig{k_}_pose_conf": rng.uniform(0.3, 0.9)}
    for j in range(3):
        has = j < n_off
        row[f"off{j}_d"] = offs[j, 0] if has else np.nan
        row[f"off{j}_w"] = offs[j, 1] if has else np.nan
    return _mirror_image_columns(row)


_IMAGE_ANGLES = ("att_shoulder_ang", "att_hip_ang", "att_sh_hip_twist", "att_torso_lean")


def _mirror_image_columns(row: dict) -> dict:
    """Mimic the real file: values above are direction-normalised (+image x = towards the
    defence); store them as ``<col>_n`` and write the raw image-frame value (x mirrored for
    ``attack_from='right'``) into ``<col>``. ``set_vx`` is stored raw only (not mirrored by
    the feature builder)."""
    a = -1.0 if row["attack_from"] == "right" else 1.0
    out = dict(row)
    for col in _IMAGE_ANGLES:
        out[f"{col}_n"] = row[col]
        out[col] = a * row[col]
    out["set_vx"] = a * row["set_vx"]
    return out


_MISSING = {
    ("att_shoulder_ang", "att_hip_ang", "att_sh_hip_twist", "att_torso_lean", "att_arm_elbow_ang",
     "att_arm_abduction", *(f"{c}_n" for c in _IMAGE_ANGLES)): 0.25,
    ("att_vd", "att_vw"): 0.10,
    ("set_dw",): 0.15,
    ("digL_speed", "digM_speed", "digR_speed"): 0.15,
}


def make_samples(n_rows: int = 1000, n_vids: int = 55, seed: int = 0, label_flip: float = LABEL_FLIP,
                 arr_noise: float = 1.0) -> pd.DataFrame:
    """Schema-compliant synthetic samples. ``true_*`` columns carry the ground truth.

    ``label_flip`` = probability of flipping ``dug``; ``arr_noise`` scales the arrival label noise.
    """
    rng = np.random.default_rng(seed)
    vids = rng.integers(1, n_vids + 1, size=n_rows)
    vids[:n_vids] = np.arange(1, n_vids + 1)  # every video present
    offsets = {v: rng.normal(0, 0.4, size=2) * np.array([1.0, 0.6]) for v in range(1, n_vids + 1)}
    rows = [_row(rng, int(v), i, offsets[int(v)], label_flip, arr_noise) for i, v in enumerate(vids)]
    df = pd.DataFrame(rows)
    out = df.copy()
    for cols, p in _MISSING.items():
        mask = rng.random(len(df)) < p
        for col in cols:
            out.loc[mask, col] = np.nan
    return out.sort_values(["vid", "clip"]).reset_index(drop=True)
