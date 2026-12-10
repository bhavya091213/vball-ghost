"""Pose descriptors from one COCO-17 keypoint array ``[17, 3]`` (x px, y px, conf).

Conventions (all functions are pure and never modify their input):
- A joint is *reliable* when its conf is finite and ``>= MIN_CONF`` (0.3; the pose
  model's conf is a raw SimCC peak and can exceed 1). Any feature whose joints are not
  all reliable is NaN.
- Angles are in degrees and use a y-UP frame (image y is negated), so 90 deg = straight
  up in the image and 0 deg = image +x.
- ``torso length`` = distance between the shoulder midpoint and the hip midpoint.
- Direction-normalised features: the camera is on the sideline, so image +x points
  towards the defenders for ``l_spike`` and away from them for ``r_spike``.
  :func:`direction_normalise` mirrors image x (x -> -x) for ``attack_from='right'`` so
  that +x always points towards the defending team. Features computed on the
  normalised array carry the suffix ``_n``. Anatomical L/R labels are NOT swapped by the
  mirror (COCO labels still name the player's real left/right).

Attacker descriptors (``attacker_pose``), keys prefixed ``att_`` in the samples table:
- ``shoulder_ang``: direction of the vector L-shoulder -> R-shoulder, (-180, 180].
  Raw image version; ``shoulder_ang_n`` is the same on the normalised array.
- ``hip_ang`` / ``hip_ang_n``: same for L-hip -> R-hip.
- ``sh_hip_twist`` / ``sh_hip_twist_n``: ``wrap(shoulder_ang - hip_ang)`` in (-180, 180]
  (image-plane proxy of trunk rotation; mirroring flips its sign).
- ``torso_lean`` / ``torso_lean_n``: signed angle of the hip-mid -> shoulder-mid vector
  from vertical, positive when the shoulders are further along +x than the hips (for
  ``_n``: leaning towards the defenders).
- ``arm_side``: 'L' or 'R', the arm whose wrist is higher in the image (hitting arm);
  needs both wrists reliable, else the side with the only reliable wrist, else ''.
- ``arm_elbow_ang``: interior angle shoulder-elbow-wrist of the hitting arm, 0..180
  (180 = straight arm). Mirror-invariant.
- ``arm_abduction``: interior angle at the hitting shoulder between the torso-down
  vector (shoulder-mid -> hip-mid) and the upper arm (shoulder -> elbow), 0..180
  (0 = arm along the body, 180 = arm straight overhead). Mirror-invariant.
- ``arm_dir_n``: signed angle from vertical of the hitting arm's shoulder -> wrist
  vector on the normalised array, positive = arm swung towards the defenders.
- ``pose_conf``: mean conf over all 17 joints (NaN joints ignored).

Digger descriptors (``digger_pose``), keys prefixed ``dig{k}_``; all mirror-invariant:
- ``crouch``: (ankle-mid y - hip-mid y) / (ankle-mid y - shoulder-mid y), image
  vertical only; ~0.5 upright, lower = deeper crouch.
- ``knee_ang``: interior hip-knee-ankle angle, mean over the legs that are reliable.
- ``stance_w``: ankle-to-ankle distance / torso length.
- ``wrist_rel_hip``: (mean wrist y - hip-mid y) / torso length, positive = hands below
  the hips (image y down).
- ``hands_apart``: wrist distance / shoulder width, with the shoulder width floored at
  ``0.3 * torso length`` (side-on players have a near-zero image shoulder width).
- ``pose_conf``: as above.
"""

from __future__ import annotations

import numpy as np

MIN_CONF = 0.3
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 11, 12, 13, 14, 15, 16
SHOULDER_FLOOR = 0.3

ATTACKER_KEYS = (
    "shoulder_ang", "shoulder_ang_n", "hip_ang", "hip_ang_n", "sh_hip_twist",
    "sh_hip_twist_n", "torso_lean", "torso_lean_n", "arm_elbow_ang", "arm_side",
    "arm_abduction", "arm_dir_n", "pose_conf",
)
DIGGER_KEYS = ("crouch", "knee_ang", "stance_w", "wrist_rel_hip", "hands_apart", "pose_conf")
NORMALISED_ATTACKER_KEYS = ("shoulder_ang_n", "hip_ang_n", "sh_hip_twist_n", "torso_lean_n",
                            "arm_dir_n")


def _check(kp: np.ndarray) -> np.ndarray:
    k = np.asarray(kp, dtype=np.float64)
    if k.shape != (17, 3):
        raise ValueError(f"keypoints must be [17, 3], got {k.shape}")
    return k


def direction_normalise(kp: np.ndarray, attack_from: str) -> np.ndarray:
    """Copy of ``kp`` with image x negated for ``attack_from='right'`` (+x = towards defence)."""
    k = _check(kp).copy()
    if attack_from == "right":
        k[:, 0] = -k[:, 0]
    elif attack_from != "left":
        raise ValueError(f"attack_from must be 'left' or 'right', got {attack_from!r}")
    return k


def reliable(kp: np.ndarray, *joints: int, min_conf: float = MIN_CONF) -> bool:
    k = _check(kp)
    sel = k[list(joints)]
    return bool(np.isfinite(sel).all() and (sel[:, 2] >= min_conf).all())


def _up(v: np.ndarray) -> np.ndarray:
    return np.array([v[0], -v[1]])  # image y-down -> y-up


def _dir_deg(kp: np.ndarray, a: int, b: int) -> float:
    if not reliable(kp, a, b):
        return float("nan")
    v = _up(kp[b, :2] - kp[a, :2])
    return wrap180(float(np.degrees(np.arctan2(v[1], v[0]))))


def wrap180(a: float) -> float:
    """Wrap an angle to (-180, 180]."""
    if not np.isfinite(a):
        return float("nan")
    r = (a + 180.0) % 360.0 - 180.0
    return 180.0 if r == -180.0 else float(r)


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return float("nan")
    c = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def joint_angle(kp: np.ndarray, a: int, b: int, c: int) -> float:
    """Interior angle a-b-c at joint ``b`` in degrees (NaN if unreliable)."""
    k = _check(kp)
    if not reliable(k, a, b, c):
        return float("nan")
    return _angle_between(k[a, :2] - k[b, :2], k[c, :2] - k[b, :2])


def _mid(kp: np.ndarray, a: int, b: int) -> np.ndarray | None:
    return (kp[a, :2] + kp[b, :2]) / 2.0 if reliable(kp, a, b) else None


def torso_length(kp: np.ndarray) -> float:
    k = _check(kp)
    sh, hp = _mid(k, L_SH, R_SH), _mid(k, L_HIP, R_HIP)
    if sh is None or hp is None:
        return float("nan")
    n = float(np.linalg.norm(sh - hp))
    return n if n > 1e-6 else float("nan")


def signed_from_vertical(v_img: np.ndarray) -> float:
    """Angle of an image vector from image-up, positive towards +x, in (-180, 180]."""
    u = _up(np.asarray(v_img, dtype=np.float64))
    if np.linalg.norm(u) < 1e-9:
        return float("nan")
    return float(np.degrees(np.arctan2(u[0], u[1])))


def pose_conf(kp: np.ndarray) -> float:
    c = _check(kp)[:, 2]
    return float(np.nanmean(c)) if np.isfinite(c).any() else float("nan")


def hitting_arm(kp: np.ndarray) -> str:
    """'L'/'R': side of the higher reliable wrist (smaller image y), '' if none."""
    k = _check(kp)
    lw, rw = reliable(k, L_WR), reliable(k, R_WR)
    if lw and rw:
        return "L" if k[L_WR, 1] < k[R_WR, 1] else "R"
    return "L" if lw else ("R" if rw else "")


def _torso_lean(k: np.ndarray) -> float:
    sh, hp = _mid(k, L_SH, R_SH), _mid(k, L_HIP, R_HIP)
    return float("nan") if sh is None or hp is None else signed_from_vertical(sh - hp)


def _arm_features(k: np.ndarray, kn: np.ndarray, side: str) -> tuple[float, float, float]:
    if not side:
        return (float("nan"),) * 3
    sh, el, wr = (L_SH, L_EL, L_WR) if side == "L" else (R_SH, R_EL, R_WR)
    elbow = joint_angle(k, sh, el, wr)
    sh_mid, hp_mid = _mid(k, L_SH, R_SH), _mid(k, L_HIP, R_HIP)
    abd = float("nan")
    if sh_mid is not None and hp_mid is not None and reliable(k, sh, el):
        abd = _angle_between(hp_mid - sh_mid, k[el, :2] - k[sh, :2])
    arm_dir = signed_from_vertical(kn[wr, :2] - kn[sh, :2]) if reliable(kn, sh, wr) else float("nan")
    return elbow, abd, arm_dir


def attacker_pose(kp: np.ndarray, attack_from: str) -> dict:
    """Attacker descriptors (see module docstring); keys = :data:`ATTACKER_KEYS`."""
    k = _check(kp)
    kn = direction_normalise(k, attack_from)
    sh, sh_n = _dir_deg(k, L_SH, R_SH), _dir_deg(kn, L_SH, R_SH)
    hp, hp_n = _dir_deg(k, L_HIP, R_HIP), _dir_deg(kn, L_HIP, R_HIP)
    side = hitting_arm(k)
    elbow, abd, arm_dir = _arm_features(k, kn, side)
    return {
        "shoulder_ang": sh, "shoulder_ang_n": sh_n, "hip_ang": hp, "hip_ang_n": hp_n,
        "sh_hip_twist": wrap180(sh - hp), "sh_hip_twist_n": wrap180(sh_n - hp_n),
        "torso_lean": _torso_lean(k), "torso_lean_n": _torso_lean(kn),
        "arm_elbow_ang": elbow, "arm_side": side, "arm_abduction": abd,
        "arm_dir_n": arm_dir, "pose_conf": pose_conf(k),
    }


def _crouch(k: np.ndarray) -> float:
    sh, hp, an = _mid(k, L_SH, R_SH), _mid(k, L_HIP, R_HIP), _mid(k, L_AN, R_AN)
    if sh is None or hp is None or an is None:
        return float("nan")
    full = an[1] - sh[1]
    return float((an[1] - hp[1]) / full) if full > 1e-6 else float("nan")


def _knee(k: np.ndarray) -> float:
    vals = [joint_angle(k, L_HIP, L_KN, L_AN), joint_angle(k, R_HIP, R_KN, R_AN)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def digger_pose(kp: np.ndarray) -> dict:
    """Digger descriptors (see module docstring); keys = :data:`DIGGER_KEYS`."""
    k = _check(kp)
    tl = torso_length(k)
    stance = wrist_rel = apart = float("nan")
    if np.isfinite(tl) and reliable(k, L_AN, R_AN):
        stance = float(np.linalg.norm(k[L_AN, :2] - k[R_AN, :2]) / tl)
    hp = _mid(k, L_HIP, R_HIP)
    if np.isfinite(tl) and hp is not None and reliable(k, L_WR, R_WR):
        wrist_rel = float(((k[L_WR, 1] + k[R_WR, 1]) / 2.0 - hp[1]) / tl)
    if np.isfinite(tl) and reliable(k, L_WR, R_WR, L_SH, R_SH):
        sw = max(float(np.linalg.norm(k[L_SH, :2] - k[R_SH, :2])), SHOULDER_FLOOR * tl)
        apart = float(np.linalg.norm(k[L_WR, :2] - k[R_WR, :2]) / sw)
    return {
        "crouch": _crouch(k), "knee_ang": _knee(k), "stance_w": stance,
        "wrist_rel_hip": wrist_rel, "hands_apart": apart, "pose_conf": pose_conf(k),
    }


def empty_attacker() -> dict:
    return {k: ("" if k == "arm_side" else float("nan")) for k in ATTACKER_KEYS}


def empty_digger() -> dict:
    return {k: float("nan") for k in DIGGER_KEYS}
