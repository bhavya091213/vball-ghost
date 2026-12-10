"""Text QA summary of a samples table (pure: returns a string)."""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY_COLS = ("court_score", "att_d", "att_w", "att_reach_rel", "n_block", "block_rel_w",
            "digL_d", "digL_w", "digM_d", "digM_w", "digR_d", "digR_w", "digM_speed",
            "flight_frames", "arr_d", "arr_w", "att_arm_elbow_ang", "digM_crouch",
            "set_vx", "post_vy")


def _dist(df: pd.DataFrame) -> str:
    lines = [f"{'column':22s} {'n':>5s} {'min':>8s} {'median':>8s} {'max':>8s}"]
    for col in KEY_COLS:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s):
                lines.append(f"{col:22s} {len(s):5d} {s.min():8.2f} {s.median():8.2f} {s.max():8.2f}")
    return "\n".join(lines)


def _digger_block(u: pd.DataFrame) -> str:
    out = []
    inside = []
    for k in "LMR":
        d, w = u.get(f"dig{k}_d"), u.get(f"dig{k}_w")
        if d is None:
            continue
        ok = d.notna() & w.notna()
        inside.append(((d >= 0) & (d <= 9) & (w >= 0) & (w <= 9))[ok])
        out.append(f"  dig{k}: mean d={d.mean():5.2f} w={w.mean():5.2f}  "
                   f"(sd d={d.std():4.2f} w={w.std():4.2f}, n={int(ok.sum())})")
    if inside:
        frac = float(pd.concat(inside).mean()) if sum(len(s) for s in inside) else np.nan
        out.insert(0, f"Fraction of digger positions inside the defending half: {frac:.3f}")
    return "\n".join(out)


def qa_summary(df: pd.DataFrame) -> str:
    parts = [f"rows: {len(df)}   usable: {int(df['usable'].sum())}"]
    reasons = df.loc[~df["usable"].astype(bool), "unusable_reason"].str.split(";").explode()
    parts.append("Unusable reasons:\n" + (reasons.value_counts().to_string() if len(reasons) else "(none)"))
    u0 = df[df["usable"].astype(bool)]
    for col in ("n_block", "n_off", "n_def"):
        if col in df.columns:
            parts.append(f"{col} histogram (usable rows):\n"
                         + u0[col].value_counts().sort_index().to_string())
    if "roles_reason" in df.columns:
        parts.append("roles_reason (top):\n" + df["roles_reason"].value_counts().head(8).to_string())
    u = df[df["usable"].astype(bool)]
    if len(u) and "arr_reason" in u.columns:
        parts.append("next_outcome x arr_reason x touched:\n" + pd.crosstab(
            u["next_outcome"], [u["arr_reason"], u["touched"].astype(str)]).to_string())
        parts.append("arr_quality:\n" + u["arr_quality"].value_counts().to_string())
        parts.append("arr_track_role:\n" + u["arr_track_role"].value_counts().to_string())
        parts.append("dug x dug_source:\n" + pd.crosstab(
            u["dug"].astype(str), u["dug_source"]).to_string())
        oob = int(u["arr_oob"].sum()) if "arr_oob" in u.columns else 0
        parts.append(f"arr_oob (arrival dropped as implausible): {oob}")
        parts.append(f"label_conflict: {int(u['label_conflict'].sum())}  "
                     f"block_touch: {int(u['arr_block_touch'].sum())}  "
                     f"block_pass: {int(u['arr_block_pass'].sum())}")
    parts.append("Distributions (usable rows):\n" + _dist(u))
    parts.append("Mean digger positions by role (usable rows):\n" + _digger_block(u))
    if len(u):
        for side in ("left", "right"):
            s = u[u["attack_from"] == side]
            if len(s):
                parts.append(f"attack_from={side} (n={len(s)}):\n" + _digger_block(s))
    return "\n\n".join(parts)
