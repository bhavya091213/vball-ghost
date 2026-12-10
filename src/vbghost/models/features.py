"""Shared data preparation for the ghost-defender models.

Context features are strictly PRE-contact and exclude every defender column, so the
arrival model cannot leak defender positioning into the value function.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

log = logging.getLogger(__name__)

CONTEXT_COLS: tuple[str, ...] = (
    "att_d", "att_w", "att_vd", "att_vw", "att_reach_rel", "att_shoulder_ang", "att_hip_ang",
    "att_sh_hip_twist", "att_torso_lean", "att_arm_elbow_ang", "att_arm_side",
    "att_arm_abduction", "set_vx", "set_vy", "set_dw", "n_block", "block_rel_w", "block_span",
)
IMAGE_ANGLE_COLS: frozenset[str] = frozenset(
    {"att_shoulder_ang", "att_hip_ang", "att_sh_hip_twist", "att_torso_lean"})
DERIVED_COLS: tuple[str, ...] = ("zone_back", "zone_right", "zone_left")
MODEL_COLS: tuple[str, ...] = CONTEXT_COLS + DERIVED_COLS
DIGGERS: tuple[str, ...] = ("L", "M", "R")
QUALITY_WEIGHT = {"good": 1.0, "approx": 0.5}
MAX_NAN_FRAC = 0.6
EXCLUDED_ARRIVAL_ROLES = ("blocker", "attacker_side")
_OFF_RE = re.compile(r"^off(\d+)_d$")


def attack_dir(df: pd.DataFrame) -> np.ndarray:
    """+1 when the attack comes from the image left (+image x = towards the defence), else -1.

    Accepts the real ``'left'/'right'`` values and the legacy ``'l_spike'/'r_spike'``.
    Unknown/missing -> +1 (no flip).
    """
    if "attack_from" not in df.columns:
        return np.ones(len(df))
    side = df["attack_from"].astype("string").str.lower().fillna("")
    return np.where(side.str.startswith("r").to_numpy(dtype=bool), -1.0, 1.0)


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def numeric_context(df: pd.DataFrame) -> pd.DataFrame:
    """Context columns as floats, direction-normalised so +image-x points to the defence.

    - ``att_arm_side`` -> +1 R / -1 L ('' or NaN -> NaN).
    - image-plane pose angles use the feature builder's ``<col>_n`` variant when present
      (x mirrored for ``attack_from='right'``); otherwise the raw column.
    - ``set_vx`` (image px/frame / img_w, NOT mirrored in samples.parquet) is multiplied
      by :func:`attack_dir`.
    Missing columns -> NaN.
    """
    out = {}
    for col in CONTEXT_COLS:
        if col == "att_arm_side" and col in df.columns:
            side = df[col].astype("string").str.upper().str[:1]
            out[col] = side.map({"R": 1.0, "L": -1.0}).astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        elif col in IMAGE_ANGLE_COLS and f"{col}_n" in df.columns:
            out[col] = _num(df, f"{col}_n")
        elif col not in df.columns:
            out[col] = np.full(len(df), np.nan)
        elif col == "set_vx":
            out[col] = attack_dir(df) * _num(df, col)
        else:
            out[col] = _num(df, col)
    # derived zone indicators (domain prior: line/cross geometry flips with the hitter's side)
    w, d = out["att_w"], out["att_d"]
    with np.errstate(invalid="ignore"):
        out["zone_back"] = np.where(np.isnan(d), np.nan, (d < -2.5).astype(float))
        out["zone_right"] = np.where(np.isnan(w), np.nan, (w > 6.0).astype(float))
        out["zone_left"] = np.where(np.isnan(w), np.nan, (w < 3.0).astype(float))
    return pd.DataFrame(out, index=df.index)


@dataclass(frozen=True)
class Preprocessor:
    """Median imputation + missing indicators + standardisation, fit on train rows only."""

    cols: tuple[str, ...]
    medians: np.ndarray
    ind_cols: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    dropped: tuple[str, ...] = field(default_factory=tuple)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        ctx = numeric_context(df)
        x = ctx[list(self.cols)].to_numpy(dtype=float)
        miss = np.isnan(x)
        x = np.where(miss, self.medians, x)
        ind = ctx[list(self.ind_cols)].isna().to_numpy(dtype=float)
        z = np.hstack([x, ind])
        return (z - self.mean) / self.std

    @property
    def n_features(self) -> int:
        return len(self.cols) + len(self.ind_cols)


def fit_preprocessor(df: pd.DataFrame) -> Preprocessor:
    ctx = numeric_context(df)
    nan_frac = ctx.isna().mean()
    keep = tuple(c for c in MODEL_COLS if nan_frac[c] <= MAX_NAN_FRAC)
    dropped = tuple(c for c in MODEL_COLS if c not in keep)
    if dropped:
        log.warning("context columns dropped (>%.0f%% NaN): %s", 100 * MAX_NAN_FRAC, dropped)
    if not keep:
        raise ValueError("no usable context columns: every column is mostly NaN")
    x = ctx[list(keep)].to_numpy(dtype=float)
    medians = np.nan_to_num(np.nanmedian(x, axis=0))
    ind_cols = tuple(c for c in keep if 0.02 <= nan_frac[c])
    proto = Preprocessor(keep, medians, ind_cols, np.zeros(0), np.ones(0), dropped)
    raw = np.hstack([np.where(np.isnan(x), medians, x), ctx[list(ind_cols)].isna().to_numpy(float)])
    std = raw.std(axis=0)
    return Preprocessor(keep, medians, ind_cols, raw.mean(axis=0), np.where(std > 1e-9, std, 1.0), dropped)


def arrival_rows(df: pd.DataFrame) -> pd.Series:
    """Rows usable for the arrival model: labelled arrival that crossed the net and was not
    stopped by the block (``arr_track_role`` not in ``blocker`` / ``attacker_side``)."""
    q = df["arr_quality"].isin(list(QUALITY_WEIGHT)).fillna(False).astype(bool)
    xy = df["arr_d"].notna() & df["arr_w"].notna()
    role = df.get("arr_track_role", pd.Series("", index=df.index)).astype("string").fillna("")
    not_block = ~role.isin(EXCLUDED_ARRIVAL_ROLES).astype(bool)
    return (q & xy & not_block).astype(bool)


def quality_weights(df: pd.DataFrame) -> np.ndarray:
    q = df["arr_quality"].astype(object).map(QUALITY_WEIGHT)
    return pd.to_numeric(q, errors="coerce").fillna(0.0).to_numpy(dtype=float)


def digger_positions(df: pd.DataFrame, suffix: str = "") -> np.ndarray:
    """[N, 3, 2] (d, w) of digL/M/R; NaN where missing."""
    cols = [[f"dig{k}_d{suffix}", f"dig{k}_w{suffix}"] for k in DIGGERS]
    return np.stack([df[c].to_numpy(dtype=float) for c in cols], axis=1)


def off_positions(df: pd.DataFrame) -> np.ndarray:
    """[N, J, 2] fixed other-defender positions (NaN padded); J may be 0."""
    idx = sorted(int(m.group(1)) for c in df.columns if (m := _OFF_RE.match(c)))
    if not idx:
        return np.zeros((len(df), 0, 2))
    return np.stack([df[[f"off{j}_d", f"off{j}_w"]].to_numpy(dtype=float) for j in idx], axis=1)


def digger_speed(df: pd.DataFrame) -> np.ndarray:
    cols = [f"dig{k}_speed" for k in DIGGERS]
    if not all(c in df.columns for c in cols):
        return np.full((len(df), 3), np.nan)
    return df[cols].to_numpy(dtype=float)


def attack_zone(df: pd.DataFrame) -> np.ndarray:
    """Coarse attack zone in the defenders' frame: back / att_right(w>6) / middle / att_left(w<3).

    att_w > 6 is the defenders' right = the attackers' zone 4 (left side hitter).
    """
    d = df["att_d"].to_numpy(dtype=float)
    w = df["att_w"].to_numpy(dtype=float)
    zone = np.where(w > 6.0, "z4", np.where(w < 3.0, "z2", "z3"))
    zone = np.where(d < -2.5, "back", zone)
    return np.where(np.isnan(w), "unknown", zone)


def group_folds(groups: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped K-fold with a seeded random assignment of groups (no video split across folds)."""
    uniq = np.unique(groups)
    n_splits = int(min(n_splits, len(uniq)))
    if n_splits < 2:
        raise ValueError("need at least two videos for grouped cross-validation")
    rng = np.random.default_rng(seed)
    perm = {g: i for i, g in enumerate(rng.permutation(uniq))}
    remap = np.array([perm[g] for g in groups])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=remap))


def split_groups_in_half(groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks of two disjoint halves of the videos."""
    uniq = np.random.default_rng(seed).permutation(np.unique(groups))
    first = set(uniq[: len(uniq) // 2].tolist())
    m = np.array([g in first for g in groups])
    return m, ~m


def column_coverage(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    return {c: float(df[c].notna().mean()) if c in df.columns else 0.0 for c in cols}
