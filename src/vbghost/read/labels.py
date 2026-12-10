"""Direction labels a digger actually reads, built so that they are NOT the digger's feet.

* ``depth``: short / medium / deep from the ball's own landing depth: a true floor
  landing (``arr_floor``) first, else the ballistic 3-D fit ``arr3d_d`` (quality
  good/approx, accurate along the court), else missing. Balls touched by the block or
  that came back to the attacking side are excluded (their path is not the attack).
* ``role``: who had to play the ball (``arr_track_role``): digL / digM / digR / front
  (an off-blocker, i.e. a tip or short ball). blocker / attacker_side / none excluded.
  Residual circularity: the receiver label is partly determined by where diggers stood
  (a digger standing in the ball's path receives it), so it mixes ball direction with
  defensive positioning.
* ``linecross``: line vs cross relative to the attacker's side, from the angle between
  the attack direction (straight down the court) and the attacker -> receiver/landing
  vector. Middle attacks (attacker 3..6 m from the defenders' left) are excluded.
* ``miss``: landing depth class for non-dug balls with a true floor landing.
* continuous: ``depth_d`` (m from the net) and ``post_speed`` (filled by features).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEPTH_CUTS = (3.5, 6.5)  # m from the net: short < 3.5 <= medium < 6.5 <= deep
DEPTH_CLASSES = ("short", "medium", "deep")
ROLE_MAP = {"digL": "digL", "digM": "digM", "digR": "digR", "off": "front"}
ROLE_CLASSES = ("digL", "digM", "digR", "front")
LC_CLASSES = ("line", "cross")
LINE_MAX_DEG = 22.5
SIDE_ZONE_M = 3.0  # attacker within 3 m of a sideline -> a line/cross attack
COURT_W = 9.0
QUALITY_3D = ("good", "approx")


def depth_class(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d, float)
    out = np.where(d < DEPTH_CUTS[0], "short", np.where(d < DEPTH_CUTS[1], "medium", "deep"))
    return np.where(np.isfinite(d), out, None)


def _flag(v) -> bool:
    return v is not None and not pd.isna(v) and bool(v)


def depth_value(r: pd.Series) -> tuple[float, str]:
    """(landing depth, source) for one merged samples+arrival3d row."""
    bt = r.get("arr_block_touch")
    if (bt is not None and not pd.isna(bt) and bool(bt)) \
            or r.arr_track_role in ("blocker", "attacker_side"):
        return np.nan, "excluded_block"
    if _flag(r.arr_floor) and np.isfinite(r.arr_d) and r.arr_d >= 0:
        return float(r.arr_d), "floor"
    if r.get("quality") in QUALITY_3D and np.isfinite(r.get("arr3d_d", np.nan)) \
            and r.arr3d_d >= 0:
        return float(r.arr3d_d), "ball3d"
    return np.nan, "missing"


def toward_cross_sign(att_w: np.ndarray) -> np.ndarray:
    """+1 if cross-court means increasing w (attacker on the defenders' left), else -1."""
    return np.where(np.asarray(att_w, float) < COURT_W / 2, 1.0, -1.0)


def line_cross(att_d, att_w, tgt_d, tgt_w) -> np.ndarray:
    """'line' / 'cross' / None from attacker (canonical, att_d < 0) to target point."""
    att_d, att_w = np.asarray(att_d, float), np.asarray(att_w, float)
    tgt_d, tgt_w = np.asarray(tgt_d, float), np.asarray(tgt_w, float)
    side = (att_w < SIDE_ZONE_M) | (att_w > COURT_W - SIDE_ZONE_M)
    lat = toward_cross_sign(att_w) * (tgt_w - att_w)
    ang = np.degrees(np.arctan2(lat, np.maximum(tgt_d - att_d, 0.5)))
    ok = side & np.isfinite(ang)
    return np.where(ok, np.where(ang < LINE_MAX_DEG, "line", "cross"), None)


def build_labels(samples: pd.DataFrame, arr3d: pd.DataFrame) -> pd.DataFrame:
    """Label table for usable clips; index aligned with ``samples`` (copy, no mutation)."""
    a = arr3d[["vid", "clip", "quality", "arr3d_d", "arr3d_w"]]
    m = samples.reset_index().merge(a, on=["vid", "clip"], how="left").set_index("index")
    m = m[m.usable.astype(bool)].copy()
    m["arr_floor"] = m.arr_floor.astype("boolean").fillna(False).astype(bool)
    dv = [depth_value(r) for _, r in m.iterrows()]
    out = pd.DataFrame(index=m.index)
    out["vid"], out["clip"] = m["vid"].astype(int), m["clip"].astype(int)
    out["depth_d"] = [v for v, _ in dv]
    out["depth_src"] = [s for _, s in dv]
    out["depth"] = depth_class(out.depth_d.to_numpy())
    out["role"] = m.arr_track_role.map(ROLE_MAP)
    # lateral target point: receiver feet / floor landing, else the 3-D fit's w
    w_pt = np.where(np.isfinite(m.arr_w) & (m.arr_track_role.isin(list(ROLE_MAP)) | m.arr_floor),
                    m.arr_w, np.nan)
    d_pt = np.where(np.isfinite(w_pt), m.arr_d, np.nan)
    out["pt_d"], out["pt_w"] = d_pt, w_pt
    lc_ok = out.role.notna() | (m.arr_floor.astype(bool) & (out.depth_src == "floor"))
    out["linecross"] = np.where(lc_ok, line_cross(m.att_d, m.att_w, d_pt, w_pt), None)
    miss_ok = (m.dug.astype("boolean") == False).fillna(False).to_numpy(bool) & (out.depth_src == "floor").to_numpy()  # noqa: E712
    out["miss"] = np.where(miss_ok, out.depth, None)
    for col in ("depth", "role", "linecross", "miss"):
        out[col] = out[col].astype(object).where(out[col].notna(), None)
    return out


CLASSES = {"depth": DEPTH_CLASSES, "role": ROLE_CLASSES, "linecross": LC_CLASSES,
           "miss": DEPTH_CLASSES}


def label_counts(labels: pd.DataFrame) -> dict:
    res = {}
    for t, cls in CLASSES.items():
        v = labels[t].dropna()
        res[t] = {"n": int(len(v)), "videos": int(labels.loc[v.index, "vid"].nunique()),
                  **{c: int((v == c).sum()) for c in cls}}
    res["depth_src"] = labels.depth_src.value_counts().to_dict()
    return res
