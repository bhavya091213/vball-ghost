"""Spike outcome from the annotated clip sequence (re-exported by ``events.outcome``).

Clip ids are original video frame ids, so ``gap = next.clip - clip`` is in frames. With
A = attacking side and D = defending side, every spike gets one ``outcome``:

1. In-rally transition (the next annotated clip is at most ``max_gap`` frames later):
     D_pass / D_set / D_spike -> 'dug'                 (source 'rally_next')
     A_pass / A_set / A_spike -> 'blocked_or_covered'  (ball came back to the attackers:
                                 block cover / re-attack; no dig, no kill)
     A_winpoint               -> 'kill'                (source 'winpoint')
     D_winpoint               -> 'attack_error_or_block'
2. Otherwise the spike ended the annotated rally ("terminal"). The point winner is taken
   from, in order:
     a. a winpoint clip after the spike, before the next non-winpoint clip and within
        ``next_rally_max_gap`` frames (source 'winpoint_standalone');
     b. the first action of the next annotated rally if it starts within
        ``next_rally_max_gap`` frames: its side is the serve-receiving team, i.e. the
        team that LOST the point (source 'next_rally').
   Winner == A -> 'kill', winner == D -> 'attack_error_or_block' (attack out/net or
   stuff block). No evidence -> 'terminal_unknown'.

Thresholds (scripts/explore_rally_outcomes.py, 55 videos, 4830 clips): consecutive-clip
gaps have an empty valley between 200 and 300 frames (1 of 4775 pairs), so a rally
breaks at > 250 frames. A winpoint's side differs from the side receiving the next rally
in 62/64 cases (97%) when that rally starts <= 1000 frames later, and only ~50% (chance;
rallies were skipped) beyond, hence ``next_rally_max_gap`` = 1000. This also confirms
that ``X_winpoint`` means side X won the point (the winner serves, the loser receives).

``outcome_conf`` is a heuristic confidence in the label (not a calibrated probability).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vbghost.geometry.court import attack_side_from_activity, other_side

OUTCOMES = ("dug", "blocked_or_covered", "kill", "attack_error_or_block",
            "terminal_unknown")
OUTCOME_SOURCES = ("rally_next", "winpoint", "winpoint_standalone", "next_rally", "none")
SPIKE_ACTIVITIES = ("l_spike", "r_spike")
RALLY_GAP = 250  # frames; consecutive clips further apart belong to different rallies
DEFAULT_MAX_GAP = RALLY_GAP
NEXT_RALLY_MAX_GAP = 1000  # frames; beyond this the next annotated rally may not be the next point
DUP_GAP = 15  # same activity re-annotated within this many frames = duplicate clip

CONF_RALLY_NEXT = 0.9
CONF_WINPOINT = 0.95
CONF_WINPOINT_STANDALONE = 0.85
CONF_NEXT_RALLY_PASS = 0.95  # 97% winpoint agreement at <= 1000 frames
CONF_NEXT_RALLY_OTHER = 0.8  # first annotated action is a set/spike (reception skipped)
CONF_DISAGREE = 0.5  # winpoint and next-rally receiver disagree; winpoint wins

_PREFIX = {"left": "l", "right": "r"}
_SIDE = {"l": "left", "r": "right"}
_OUT_COLS = ["vid", "clip", "attack_from", "next_clip", "gap", "next_activity", "outcome",
             "outcome_source", "outcome_conf", "terminal", "winner_winpoint",
             "winner_next_rally", "next_rally_gap", "dup_of_prev"]


def _norm(act: str) -> str:
    return act.strip().lower().replace("-", "_")


def _side_of(act: str) -> str:
    return _SIDE[_norm(act)[:1]]


def _is_winpoint(act: str) -> bool:
    return _norm(act).endswith("winpoint")


def classify_transition(attack_from: str, next_activity: str | None, gap: float | None,
                        max_gap: int = DEFAULT_MAX_GAP) -> str:
    """In-rally outcome for one spike from the next clip's activity.

    Returns 'terminal_unknown' when there is no next clip within ``max_gap`` frames (the
    caller may resolve it from winpoints / the next rally).
    """
    if next_activity is None or gap is None or not np.isfinite(gap) or gap > max_gap:
        return "terminal_unknown"
    act = _norm(next_activity)
    if act[:1] not in _SIDE:
        raise ValueError(f"Cannot infer side from activity {next_activity!r}")
    same_side = _SIDE[act[:1]] == attack_from
    if _is_winpoint(act):
        return "kill" if same_side else "attack_error_or_block"
    return "blocked_or_covered" if same_side else "dug"


def _point_winner(acts: list[str], clips: np.ndarray, i: int, next_rally_max_gap: int
                  ) -> tuple[str | None, str | None, float]:
    """Winner by (standalone) winpoint and by next-rally receiver after terminal clip i.

    Returns (winner_by_winpoint, winner_by_next_rally, next_rally_gap)."""
    limit = clips[i] + next_rally_max_gap
    wp_sides: set[str] = set()
    j = i + 1
    while j < len(acts) and _is_winpoint(acts[j]):
        if clips[j] <= limit:
            wp_sides.add(_side_of(acts[j]))
        j += 1
    by_wp = next(iter(wp_sides)) if len(wp_sides) == 1 else None
    if j >= len(acts):
        return by_wp, None, float("nan")
    gap = float(clips[j] - clips[i])
    by_next = other_side(_side_of(acts[j])) if gap <= next_rally_max_gap else None
    return by_wp, by_next, gap


def _resolve_terminal(attack_from: str, by_wp: str | None, by_next: str | None,
                      next_first: str | None) -> tuple[str, str, float]:
    if by_wp is None and by_next is None:
        return "terminal_unknown", "none", float("nan")
    if by_wp is not None:
        winner, src = by_wp, "winpoint_standalone"
        conf = CONF_WINPOINT_STANDALONE if by_next in (None, by_wp) else CONF_DISAGREE
    else:
        winner, src = by_next, "next_rally"
        is_pass = next_first is not None and _norm(next_first).endswith("pass")
        conf = CONF_NEXT_RALLY_PASS if is_pass else CONF_NEXT_RALLY_OTHER
    outcome = "kill" if winner == attack_from else "attack_error_or_block"
    return outcome, src, conf


def _video_outcomes(heads: pd.DataFrame, max_gap: int, next_rally_max_gap: int) -> pd.DataFrame:
    """Outcome columns for every spike head of one video (heads sorted by clip)."""
    acts = heads["group_activity"].tolist()
    clips = heads["clip"].to_numpy()
    rows = []
    for i, act in enumerate(acts):
        if act not in SPIKE_ACTIVITIES:
            continue
        att = attack_side_from_activity(act)
        nxt = acts[i + 1] if i + 1 < len(acts) else None
        gap = float(clips[i + 1] - clips[i]) if nxt is not None else None
        outcome = classify_transition(att, nxt, gap, max_gap)
        by_wp, by_next, nr_gap = _point_winner(acts, clips, i, next_rally_max_gap)
        terminal = outcome == "terminal_unknown"
        if not terminal:
            src = "winpoint" if _is_winpoint(nxt) else "rally_next"
            conf = CONF_WINPOINT if src == "winpoint" else CONF_RALLY_NEXT
            if src == "winpoint" and by_next is not None and by_next != _side_of(nxt):
                conf = CONF_DISAGREE
            if src == "winpoint":
                by_wp = _side_of(nxt)
            else:  # the rally goes on: no point winner / next rally for this spike
                by_wp, by_next, nr_gap = None, None, float("nan")
        else:
            j = i + 1
            while j < len(acts) and _is_winpoint(acts[j]):
                j += 1
            first = acts[j] if j < len(acts) else None
            outcome, src, conf = _resolve_terminal(att, by_wp, by_next, first)
        rows.append({"head": heads.index[i], "outcome": outcome, "outcome_source": src,
                     "outcome_conf": conf, "terminal": terminal, "winner_winpoint": by_wp,
                     "winner_next_rally": by_next, "next_rally_gap": nr_gap})
    return pd.DataFrame(rows, columns=["head", "outcome", "outcome_source", "outcome_conf",
                                       "terminal", "winner_winpoint", "winner_next_rally",
                                       "next_rally_gap"])


def next_clip_outcome(clips: pd.DataFrame, max_gap: int = DEFAULT_MAX_GAP,
                      next_rally_max_gap: int = NEXT_RALLY_MAX_GAP) -> pd.DataFrame:
    """Outcome per spike clip (see the module docstring for the rule).

    ``clips`` needs columns vid, clip, group_activity (``l-spike``/``l_spike`` both ok).
    Returns one row per spike clip with columns ``_OUT_COLS``: next_clip / gap /
    next_activity describe the next annotated clip after collapsing duplicates;
    ``winner_*`` are 'left'/'right'/None; ``outcome`` is a pandas Categorical over
    ``OUTCOMES``. The input is not modified.
    """
    missing = {"vid", "clip", "group_activity"} - set(clips.columns)
    if missing:
        raise ValueError(f"clips is missing columns {sorted(missing)}")
    df = clips[["vid", "clip", "group_activity"]].sort_values(["vid", "clip"])
    df = df.assign(group_activity=df["group_activity"].map(_norm)).reset_index(drop=True)
    # The real annotations contain near-duplicate clips: the same action annotated twice
    # a few frames apart (spike -> same-side spike at gap 5-10). Collapse such runs so
    # every member looks past the run to the real next action.
    grouped = df.groupby("vid", sort=False)
    dup = ((df["group_activity"] == grouped["group_activity"].shift(1))
           & ((df["clip"] - grouped["clip"].shift(1)) <= DUP_GAP)).to_numpy()
    run = (~dup).cumsum()
    heads = df[~dup]
    hg = heads.groupby("vid", sort=False)
    nxt = pd.DataFrame({"next_clip": hg["clip"].shift(-1).to_numpy(),
                        "next_activity": hg["group_activity"].shift(-1).to_numpy()},
                       index=run[~dup])
    per_head = [_video_outcomes(h, max_gap, next_rally_max_gap)
                for _, h in heads.groupby("vid", sort=False)]
    res = pd.concat(per_head, ignore_index=True) if per_head else pd.DataFrame(
        columns=["head"])
    res.index = run[res["head"].to_numpy(dtype=int)] if len(res) else res.index
    df = df.assign(next_clip=nxt["next_clip"].reindex(run).to_numpy(),
                   next_activity=nxt["next_activity"].reindex(run).to_numpy(),
                   dup_of_prev=dup)
    spikes = df[df["group_activity"].isin(SPIKE_ACTIVITIES)].copy()
    spike_runs = run[spikes.index.to_numpy()]
    for col in _OUT_COLS[6:-1]:
        spikes[col] = res[col].reindex(spike_runs).to_numpy() if len(res) else np.nan
    spikes["outcome"] = pd.Categorical(
        res["outcome"].reindex(spike_runs).to_numpy() if len(res) else [],
        categories=OUTCOMES)
    spikes["attack_from"] = spikes["group_activity"].map(attack_side_from_activity)
    spikes["gap"] = spikes["next_clip"] - spikes["clip"]
    spikes["outcome_conf"] = spikes["outcome_conf"].astype(float)
    spikes["terminal"] = spikes["terminal"].astype(bool)
    return spikes[_OUT_COLS].reset_index(drop=True)
