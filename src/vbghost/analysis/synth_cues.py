"""Synthetic samples + sequences with PLANTED cue effects of known size (and nulls).

Used to prove the analysis pipeline recovers true effects with the right sign and
size and does not flag null cues. Schema follows docs/pipeline-contract.md.
All effects are stated in the oriented frame of `features.py` (s = side sign).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vbghost.analysis.features import pose_from_kpts, side_sign

# planted WHERE effects (metres per natural unit)
CROSS_PER_SH_DEG = 0.04        # shoulder line rotated towards cross: +0.4 m per 10 deg
CROSS_PER_BLOCK_M = -0.8       # block shifted towards cross pushes the ball to the line
CROSS_PER_VW = 6.0             # approach drift towards cross: +0.3 m per 0.05 m/frame
DEPTH_PER_REACH = 3.0          # +0.3 m deeper per 0.1 box heights of reach
DEPTH_PER_ELBOW_DEG = 0.025    # +0.25 m deeper per 10 deg straighter arm
DEPTH_PER_BLOCKER = -0.4       # each extra blocker shortens the attack 0.4 m
PLANTED_WHERE = {("cross_m", "att_shoulder_ang_o"): CROSS_PER_SH_DEG,
                 ("cross_m", "block_rel_w_o"): CROSS_PER_BLOCK_M,
                 ("cross_m", "att_vw_o"): CROSS_PER_VW,
                 ("arr_d", "att_reach_rel"): DEPTH_PER_REACH,
                 ("arr_d", "att_arm_elbow_ang"): DEPTH_PER_ELBOW_DEG,
                 ("arr_d", "n_block"): DEPTH_PER_BLOCKER}
NULL_WHERE = ["att_torso_lean_o", "att_arm_abduction", "att_sh_hip_twist_o", "set_vy",
              "block_span", "set_dw_o", "set_vx_o", "att_vd", "att_arm_right"]
# planted WHEN: pose information exists from this offset on; diggers react from this
POSE_ONSET = -3     # pose carries the full signal from this offset on (step change)
DIGGER_ONSET = -4   # diggers start stepping after this offset (first displacement at -3)
DIGGER_CORRECT_P = 0.75
# planted READINESS (log-odds per natural unit)
LOGIT_PER_CROUCH = -6.0        # lower crouch ratio (deeper) helps: OR 1.82 per -0.1
LOGIT_PER_WRIST = 0.7          # hands below hips helps
LOGIT_PER_TOWARD = 8.0         # moving towards the ball helps: +0.8 per 0.1 m/frame
NULL_READY = ["knee_ang", "stance_w", "hands_apart", "speed"]

T = 20
OFFSETS = np.arange(-10, 10)
DIGGER_HOME = np.array([[6.0, 1.5], [7.5, 4.5], [6.0, 7.5]])


@dataclass(frozen=True)
class SynthData:
    samples: pd.DataFrame
    sequences: dict[str, np.ndarray]


def _rot(v: np.ndarray, deg: np.ndarray) -> np.ndarray:
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def _ramp(onset: int) -> np.ndarray:
    """Step: 0 before `onset`, 1 from `onset` on."""
    return (OFFSETS >= onset).astype(float)


def _keypoints(sh: np.ndarray, hip: np.ndarray, elbow: np.ndarray, abduct: np.ndarray,
               right: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Attacker COCO-17 keypoints [N, T, 17, 3] (box-normalised, y down)."""
    n = len(sh)
    k = np.zeros((n, T, 17, 3))
    k[..., 2] = 0.9
    half = 0.1
    for (li, ri, cy, ang) in [(5, 6, 0.30, sh), (11, 12, 0.55, hip)]:
        d = half * np.stack([np.cos(np.radians(ang)), np.sin(np.radians(ang))], -1)
        k[..., li, :2] = np.array([0.5, cy]) - d
        k[..., ri, :2] = np.array([0.5, cy]) + d
    k[..., 0, :2] = [0.5, 0.15]
    sgn = np.where(right, 1.0, -1.0)[:, None]
    hs = np.where(right[:, None, None], k[..., 6, :2], k[..., 5, :2])
    up = _rot(np.broadcast_to([0.0, 1.0], hs.shape), -sgn * abduct)
    el = hs + 0.15 * up
    wr = el + 0.15 * _rot(-up, sgn * elbow)
    oh = np.where(right[:, None, None], k[..., 5, :2], k[..., 6, :2])
    ow = oh + np.array([0.0, 0.3])
    hi_e, hi_w, lo_e, lo_w = (6 + 2, 6 + 4, 5 + 2, 5 + 4)
    k[..., hi_e, :2] = np.where(right[:, None, None], el, oh + [0, 0.15])
    k[..., hi_w, :2] = np.where(right[:, None, None], wr, ow)
    k[..., lo_e, :2] = np.where(right[:, None, None], oh + [0, 0.15], el)
    k[..., lo_w, :2] = np.where(right[:, None, None], ow, wr)
    k[..., 13:17, :2] = [[0.45, 0.75], [0.55, 0.75], [0.45, 0.95], [0.55, 0.95]]
    k[..., :2] += rng.normal(0, 0.004, k[..., :2].shape)
    return k


def _attack(n: int, vids: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    kind = rng.choice(3, n, p=[0.4, 0.4, 0.2])
    att_w = np.select([kind == 0, kind == 1], [rng.normal(1.2, 0.5, n),
                      rng.normal(7.8, 0.5, n)], rng.normal(4.5, 0.6, n))
    s = side_sign(att_w)
    a = rng.choice([1.0, -1.0], n)
    n_block = rng.choice(4, n, p=[0.1, 0.35, 0.4, 0.15]).astype(float)
    df = pd.DataFrame({
        "vid": vids, "clip": np.arange(n) * 10 + 20,
        "attack_from": np.where(a > 0, "l_spike", "r_spike"), "c": 20,
        "att_d": -rng.normal(2.5, 0.6, n), "att_w": att_w,
        "att_vd": rng.normal(0.15, 0.05, n), "att_vw": s * rng.normal(0, 0.05, n),
        "att_reach_rel": rng.normal(0.6, 0.1, n),
        "set_vx": a * rng.normal(0.01, 0.005, n), "set_vy": rng.normal(0, 0.005, n),
        "set_dw": s * rng.normal(0, 1.0, n), "n_block": n_block,
        "block_rel_w": np.where(n_block > 0, s * rng.normal(0, 0.6, n), np.nan),
        "block_span": np.where(n_block > 0, 0.6 * n_block + rng.normal(0.4, 0.3, n), np.nan),
    })
    return df


def _where_targets(df: pd.DataFrame, sh_o: np.ndarray, elbow: np.ndarray,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    s = side_sign(df["att_w"].to_numpy())
    vid_u = rng.normal(0, 0.4, df["vid"].max() + 1)[df["vid"].to_numpy()]
    cross = (2.0 + CROSS_PER_SH_DEG * sh_o
             + CROSS_PER_BLOCK_M * np.nan_to_num(s * df["block_rel_w"].to_numpy())
             + CROSS_PER_VW * s * df["att_vw"].to_numpy() + vid_u + rng.normal(0, 1.3, len(df)))
    depth = (5.0 + DEPTH_PER_REACH * (df["att_reach_rel"].to_numpy() - 0.6)
             + DEPTH_PER_ELBOW_DEG * (elbow - 150) + DEPTH_PER_BLOCKER * (df["n_block"] - 1.5)
             + 0.75 * vid_u + rng.normal(0, 1.3, len(df)))
    return df["att_w"].to_numpy() + s * cross, np.clip(depth.to_numpy(), 0.2, 10.0)


def _diggers(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Digger tracks [N, 3, T, 2] (d, w) that start reacting at DIGGER_ONSET."""
    n = len(arr)
    home = DIGGER_HOME[None] + rng.normal(0, 0.6, (n, 3, 2))
    to_arr = arr[:, None, :] - home
    good = to_arr / (np.linalg.norm(to_arr, axis=-1, keepdims=True) + 1e-9)
    ang = rng.uniform(0, 2 * np.pi, (n, 3))
    rand = np.stack([np.cos(ang), np.sin(ang)], -1)
    direction = np.where((rng.random((n, 3)) < DIGGER_CORRECT_P)[..., None], good, rand)
    speed = rng.uniform(0.06, 0.16, (n, 3, 1, 1))
    steps = np.clip(OFFSETS - DIGGER_ONSET, 0, None)[None, None, :, None]
    track = home[:, :, None, :] + direction[:, :, None, :] * speed * steps
    return track + rng.normal(0, 0.01, track.shape)


def _readiness(df: pd.DataFrame, dig: np.ndarray, arr: np.ndarray,
               rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    j0 = 10
    cols: dict[str, np.ndarray] = {}
    pos_c = dig[:, :, j0, :]
    dist = np.linalg.norm(pos_c - arr[:, None, :], axis=-1)
    near = np.argmin(dist, 1)
    vel = (dig[:, :, j0, :] - dig[:, :, j0 - 3, :]) / 3
    vel5 = (dig[:, :, j0, :] - dig[:, :, j0 - 5, :]) / 5   # same definition as readiness.py
    to_arr = (arr[:, None, :] - dig[:, :, j0 - 5, :])
    toward = np.sum(vel5 * to_arr, -1) / (np.linalg.norm(to_arr, axis=-1) + 1e-9)
    pose = {"crouch": rng.normal(0.55, 0.07, (n, 3)), "knee_ang": rng.normal(130, 20, (n, 3)),
            "stance_w": rng.normal(1.2, 0.3, (n, 3)), "wrist_rel_hip": rng.normal(0.2, 0.4, (n, 3)),
            "hands_apart": rng.normal(1.0, 0.3, (n, 3)), "pose_conf": np.full((n, 3), 0.8)}
    for i, k in enumerate("LMR"):
        cols[f"dig{k}_d"], cols[f"dig{k}_w"] = pos_c[:, i, 0], pos_c[:, i, 1]
        cols[f"dig{k}_d_m5"], cols[f"dig{k}_w_m5"] = dig[:, i, j0 - 5, 0], dig[:, i, j0 - 5, 1]
        cols[f"dig{k}_speed"] = np.linalg.norm(vel[:, i], axis=-1)
        for name, v in pose.items():
            cols[f"dig{k}_{name}"] = v[:, i]
    r = np.arange(n)
    flight = np.clip(np.round(np.hypot(arr[:, 0] - df["att_d"], arr[:, 1] - df["att_w"]) / 0.7
                              + rng.normal(0, 1, n)), 4, 20)
    logit = (2.0 - 0.9 * dist[r, near] + 0.15 * (flight - 10)
             + LOGIT_PER_CROUCH * (pose["crouch"][r, near] - 0.55)
             + LOGIT_PER_WRIST * (pose["wrist_rel_hip"][r, near] - 0.2)
             + LOGIT_PER_TOWARD * toward[r, near])
    dug = rng.random(n) < 1 / (1 + np.exp(-logit))
    out = pd.DataFrame(cols)
    out["flight_frames"] = flight
    out["arr_track_role"] = np.array(["digL", "digM", "digR"])[near]
    out["dug"] = dug
    out["touched"] = dug | (rng.random(n) < 0.2)
    out["next_outcome"] = np.where(dug, "dug", "kill")
    return out


def make_synthetic(n: int = 1000, n_vid: int = 55, seed: int = 0) -> SynthData:
    """Samples + sequences with planted effects (see module constants)."""
    rng = np.random.default_rng(seed)
    vids = np.sort(rng.choice(n_vid, n, p=rng.dirichlet(np.full(n_vid, 3.0))))
    df = _attack(n, vids, rng)
    s = side_sign(df["att_w"].to_numpy())
    sh_o = rng.normal(0, 15, n)
    hip_o = rng.normal(0, 12, n)
    elbow = np.clip(rng.normal(150, 15, n), 90, 178)
    abduct = rng.normal(140, 15, n)
    right = rng.random(n) < 0.85
    pose_ramp, pre = _ramp(POSE_ONSET)[None], 1 - _ramp(POSE_ONSET)[None]
    sh_t = s[:, None] * sh_o[:, None] * pose_ramp + pre * rng.normal(0, 15, (n, T))
    hip_t = s[:, None] * hip_o[:, None] + rng.normal(0, 3, (n, T))
    el_t = elbow[:, None] * pose_ramp + pre * rng.normal(150, 15, (n, T))
    kpts = _keypoints(sh_t, hip_t, el_t, abduct[:, None] + 0 * el_t, right, rng)
    p0 = pose_from_kpts(kpts[:, 10])
    df["att_shoulder_ang"], df["att_hip_ang"] = p0["sh_ang"], s * hip_o
    df["att_sh_hip_twist"] = p0["twist"]
    df["att_torso_lean"] = rng.normal(0, 8, n)
    df["att_arm_elbow_ang"], df["att_arm_abduction"] = p0["elbow"], p0["abduct"]
    df["att_arm_side"] = np.where(right, "R", "L")
    df["att_pose_conf"] = 0.9
    arr_w, arr_d = _where_targets(df, sh_o, elbow, rng)
    df["arr_d"], df["arr_w"], df["arr_quality"] = arr_d, arr_w, "good"
    arr = np.stack([arr_d, arr_w], -1)
    dig = _diggers(arr, rng)
    df = pd.concat([df, _readiness(df, dig, arr, rng)], axis=1)
    a = np.where(df["attack_from"].str.startswith("l"), 1.0, -1.0)
    cross = s * (arr_w - df["att_w"].to_numpy())
    pre_v = np.stack([df["set_vx"], df["set_vy"]], -1)
    post_v = np.stack([a * 0.004 * arr_d, -a * s * 0.004 * cross], -1)
    t = OFFSETS[None, :, None]
    ball = (np.array([0.5, 0.3]) + np.where(t <= 0, t * pre_v[:, None], t * post_v[:, None])
            + rng.normal(0, 0.002, (n, T, 2)))
    # real-file convention: scalar pose angles above are in the direction-normalised frame
    # of the (pre-mirrored) keypoints -> store them as `<col>_n`, raw = image frame
    for col in ("att_shoulder_ang", "att_hip_ang", "att_sh_hip_twist", "att_torso_lean"):
        df[f"{col}_n"] = df[col].to_numpy(float)
        df[col] = a * df[col].to_numpy(float)
    df["attack_from"] = np.where(a > 0, "left", "right")
    df["usable"] = True
    seq = {"att_kpts": kpts.astype(np.float32), "dig_dw": dig.astype(np.float32),
           "ball_px": ball.astype(np.float32), "row": np.arange(n)}
    return SynthData(df, seq)
