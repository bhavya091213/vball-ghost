"""Targets, orientation conventions and cue families for the cue analyses.

Line vs cross-court target
--------------------------
`side_sign s = +1 if att_w < 4.5 else -1` points from the attacker's sideline towards
the far sideline (court centre) in the canonical defending frame. Then

    cross_m = s * (arr_w - att_w)

is the lateral travel of the attack in metres, positive = cross-court (angled away
from the attacker's own sideline), ~0 or negative = down the line. Because the
canonical frame is a proper rotation for both `l_spike` and `r_spike`, this is the
same quantity for left- and right-side attackers. Middle attacks (|att_w - 4.5| <
`MIDDLE_BAND`) have no meaningful line/cross, so they are excluded from that target.

Lateral cues are oriented the same way (multiplied by s) so that a positive value
means "towards cross-court". Image-plane angles are multiplied by s as well: mirroring
an r_spike image horizontally turns it into an l_spike scene with w' = 9 - w and
negates line angles, so s * angle is the mirror-invariant version.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vbghost.models.features import arrival_rows

MIDDLE_BAND = 0.75
IMAGE_ANGLES = ("att_shoulder_ang", "att_sh_hip_twist", "att_torso_lean")

CONTEXT = ["att_d", "att_w_pin", "from_left"]
FAMILIES: dict[str, list[str]] = {
    "approach": ["att_vd", "att_vw_o", "att_reach_rel"],
    "set": ["set_vx_o", "set_vy", "set_dw_o"],
    "block": ["n_block", "block_rel_w_o", "block_span"],
    "pose": ["att_shoulder_ang_o", "att_sh_hip_twist_o", "att_torso_lean_o",
             "att_arm_elbow_ang", "att_arm_abduction", "att_arm_right"],
}
# human-readable unit for effect sizes: (unit label, step in natural units)
UNITS: dict[str, tuple[str, float]] = {
    "att_d": ("m", 1.0), "att_w_pin": ("m", 1.0), "att_vd": ("m/frame", 0.05),
    "att_vw_o": ("m/frame", 0.05), "att_reach_rel": ("box heights", 0.1),
    "set_vx_o": ("img-width/frame", 0.005), "set_vy": ("img-width/frame", 0.005),
    "set_dw_o": ("m", 1.0), "n_block": ("blockers", 1.0), "block_rel_w_o": ("m", 1.0),
    "block_span": ("m", 1.0), "att_shoulder_ang_o": ("deg", 10.0),
    "att_sh_hip_twist_o": ("deg", 10.0), "att_torso_lean_o": ("deg", 10.0),
    "att_arm_elbow_ang": ("deg", 10.0), "att_arm_abduction": ("deg", 10.0),
    "att_arm_right": ("right arm vs left", 1.0),
}
TARGETS = {"cross_m": "lateral travel towards cross-court (m)",
           "arr_d": "arrival depth from the net (m)"}


def side_sign(att_w: np.ndarray) -> np.ndarray:
    """+1 when the attacker is on the defenders' left half (w < 4.5), else -1."""
    return np.where(np.asarray(att_w, float) < 4.5, 1.0, -1.0)


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    return df[name].to_numpy(float) if name in df.columns else np.full(len(df), np.nan)


def build_frame(samples: pd.DataFrame) -> pd.DataFrame:
    """Return a new analysis frame with targets and oriented cues (input untouched)."""
    s = side_sign(_col(samples, "att_w"))
    att_w = _col(samples, "att_w")
    out = pd.DataFrame({"vid": samples["vid"].to_numpy(), "s": s})
    out["att_d"] = _col(samples, "att_d")
    out["att_w"] = att_w
    out["att_w_pin"] = np.abs(att_w - 4.5)
    out["from_left"] = (samples.get("attack_from", pd.Series(["l"] * len(samples)))
                        .astype(str).str.startswith("l").to_numpy(float))
    for raw in ["att_vw", "set_dw", "block_rel_w"]:
        out[f"{raw}_o"] = s * _col(samples, raw)
    # image-plane angles: use the builder's direction-normalised `<col>_n` (image x
    # mirrored for attack_from='right') when present, then orient by s as above
    for raw in IMAGE_ANGLES:
        src = f"{raw}_n" if f"{raw}_n" in samples.columns else raw
        out[f"{raw}_o"] = s * _col(samples, src)
    # image x axis runs along the court length: orient so + means "towards defenders"
    a = np.where(out["from_left"].to_numpy() > 0.5, 1.0, -1.0)
    out["set_vx_o"] = a * _col(samples, "set_vx")
    for raw in ["att_vd", "att_reach_rel", "set_vy", "n_block", "block_span",
                "att_arm_elbow_ang", "att_arm_abduction"]:
        out[raw] = _col(samples, raw)
    side = samples.get("att_arm_side", pd.Series([None] * len(samples))).astype(str)
    out["att_arm_right"] = np.where(side.str.upper().str.startswith("R"), 1.0,
                                    np.where(side.str.upper().str.startswith("L"), 0.0, np.nan))
    arr_w = _col(samples, "arr_w")
    out["arr_d"] = _col(samples, "arr_d")
    out["arr_w"] = arr_w
    cross = s * (arr_w - att_w)
    out["cross_m"] = np.where(out["att_w_pin"] >= MIDDLE_BAND, cross, np.nan)
    if "arr_quality" in samples.columns:
        # no label, block touch or ball back on the attacking side: not an attack direction
        bad = ~arrival_rows(samples).to_numpy(dtype=bool)
        out.loc[bad, ["arr_d", "arr_w", "cross_m"]] = np.nan
    return out


def restrict_usable(samples: pd.DataFrame, seq: dict[str, np.ndarray] | None = None,
                    ) -> tuple[pd.DataFrame, dict[str, np.ndarray] | None]:
    """Keep ``usable`` rows (if the column exists); re-index ``seq['row']`` to match.

    Returns new objects; inputs are untouched.
    """
    if "usable" not in samples.columns:
        return samples.reset_index(drop=True), seq
    keep = samples["usable"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    new_idx = np.full(len(samples), -1)
    new_idx[keep] = np.arange(int(keep.sum()))
    out = samples[keep].reset_index(drop=True)
    if seq is None:
        return out, None
    rows = np.asarray(seq["row"], int)
    m = keep[rows]
    new_seq = {k: (np.asarray(v)[m] if np.ndim(v) and len(v) == len(rows) else v) for k, v in seq.items()}
    new_seq["row"] = new_idx[rows[m]]
    return out, new_seq


def usable_columns(df: pd.DataFrame, cols: list[str], max_nan: float = 0.5,
                   ) -> tuple[list[str], dict[str, str]]:
    """Split columns into usable ones and skipped ones with the reason."""
    keep: list[str] = []
    skipped: dict[str, str] = {}
    for c in cols:
        if c not in df.columns:
            skipped[c] = "column missing"
            continue
        frac = float(df[c].isna().mean())
        if frac > max_nan:
            skipped[c] = f"{frac:.0%} NaN (> {max_nan:.0%})"
        elif float(np.nanstd(df[c].to_numpy(float))) == 0:
            skipped[c] = "constant"
        else:
            keep.append(c)
    return keep, skipped


# ---------------------------------------------------------------- keypoint features
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12


def _line_angle(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Image-plane angle of the line p->q in degrees, wrapped to (-90, 90]."""
    ang = np.degrees(np.arctan2(q[..., 1] - p[..., 1], q[..., 0] - p[..., 0]))
    return (ang + 90.0) % 180.0 - 90.0


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u, v = a - b, c - b
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def pose_from_kpts(kpts: np.ndarray, min_conf: float = 0.2) -> dict[str, np.ndarray]:
    """Attacker pose descriptors from COCO-17 keypoints [..., 17, 3] (image y down).

    Hitting arm = the side whose wrist is higher in the image. Returns arrays shaped
    like kpts[..., 0, 0]; NaN where a needed joint is below `min_conf`.
    """
    xy = np.where((kpts[..., 2] >= min_conf)[..., None], kpts[..., :2], np.nan)
    sh = _line_angle(xy[..., L_SH, :], xy[..., R_SH, :])
    hip = _line_angle(xy[..., L_HIP, :], xy[..., R_HIP, :])
    mid_sh = (xy[..., L_SH, :] + xy[..., R_SH, :]) / 2
    mid_hip = (xy[..., L_HIP, :] + xy[..., R_HIP, :]) / 2
    lean = np.degrees(np.arctan2(mid_sh[..., 0] - mid_hip[..., 0],
                                 mid_hip[..., 1] - mid_sh[..., 1]))
    right = xy[..., R_WR, 1] < xy[..., L_WR, 1]
    pick = lambda l, r: np.where(right[..., None], xy[..., r, :], xy[..., l, :])  # noqa: E731
    shd, elb, wr = pick(L_SH, R_SH), pick(L_EL, R_EL), pick(L_WR, R_WR)
    hipk = pick(L_HIP, R_HIP)
    torso = np.linalg.norm(mid_sh - mid_hip, axis=-1) + 1e-9
    return {"sh_ang": sh, "twist": (sh - hip + 90.0) % 180.0 - 90.0, "lean": lean,
            "elbow": _joint_angle(shd, elb, wr), "abduct": _joint_angle(hipk, shd, elb),
            "wrist_h": (shd[..., 1] - wr[..., 1]) / torso}
