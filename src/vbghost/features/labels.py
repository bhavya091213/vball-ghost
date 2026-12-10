"""Final ``dug`` label (owned here; the contract defers the rule to this module).

``dug`` answers "did the defence keep this attack in play?" and is a nullable boolean.
``next_outcome`` is the annotation outcome from :mod:`vbghost.events.rally_outcome`:
1. Annotation (``dug_source='next_clip'``): ``'dug'`` (the defending side plays the ball
   next in the same rally) -> True; ``'kill'`` (terminal, attacking side won the point)
   -> False.
2. Excluded (``dug_source='excluded'``, dug ``<NA>``): ``'blocked_or_covered'`` (the
   attacking side played the ball next: block cover / re-attack, the diggers never had
   the ball) and ``'attack_error_or_block'`` (terminal, defending side won: attack out /
   in the net / stuff block). The dig question does not apply to them.
3. Anything else (``'terminal_unknown'``, legacy ``'unknown'``) falls back to image
   evidence (``dug_source='image'``):
   - True if a non-blocker defender touched the ball (``touched`` and role in
     digL/digM/digR/off, quality not ``none``) and the ball then rises in the image
     (from its lowest image point in ``arr_idx .. arr_idx+2`` its y decreases by
     >= ``RISE_PX`` px within ``RISE_FRAMES`` frames);
   - False if nobody touched it and it reached the floor inside the defending half
     with ``arr_quality == 'good'``;
   - otherwise unknown (``<NA>``, ``dug_source='none'``).
``dug_strict`` = ``next_outcome == 'dug'``.
``label_conflict`` flags next_outcome 'dug' while the image says the ball landed
untouched in the court with good quality (one of the two sources is wrong).
"""

from __future__ import annotations

import numpy as np

RISE_PX = 3.0
RISE_FRAMES = 4
DIGGER_ROLES = ("digL", "digM", "digR", "off")
OUTCOME_DUG = {"dug": True, "kill": False}
OUTCOME_EXCLUDED = ("blocked_or_covered", "attack_error_or_block")


def dug_from_outcome(next_outcome: str) -> tuple[bool | None, str]:
    """Annotation-only label -> (dug or None, dug_source); 'none' if it needs images."""
    if next_outcome in OUTCOME_DUG:
        return OUTCOME_DUG[next_outcome], "next_clip"
    if next_outcome in OUTCOME_EXCLUDED:
        return None, "excluded"
    return None, "none"


def ball_rises_after(ball: np.ndarray, i: int) -> bool:
    """From the lowest image point in ``i .. i+2``, the ball rises by >= RISE_PX px
    within the next RISE_FRAMES frames."""
    b = np.asarray(ball, dtype=np.float64)
    if not 0 <= i < len(b):
        return False
    win = b[i: i + 3, 1]
    if not np.isfinite(win).any():
        return False
    m = i + int(np.nanargmax(win))
    after = b[m + 1: m + 1 + RISE_FRAMES, 1]
    after = after[np.isfinite(after)]
    return bool(after.size and (b[m, 1] - after.min()) >= RISE_PX)


def _landed_in(d: float, w: float) -> bool:
    return bool(np.isfinite(d) and np.isfinite(w) and 0.0 <= d <= 9.0 and 0.0 <= w <= 9.0)


def dug_label(next_outcome: str, touched: bool, role: str, quality: str, floor: bool,
              arr_d: float, arr_w: float, ball: np.ndarray, arr_idx: int
              ) -> tuple[bool | None, str, bool]:
    """-> (dug or None, dug_source, label_conflict)."""
    landed_untouched = (not touched) and floor and quality == "good" and _landed_in(arr_d, arr_w)
    dug, source = dug_from_outcome(next_outcome)
    if source != "none":
        return dug, source, bool(dug) and landed_untouched
    if touched and role in DIGGER_ROLES and quality != "none" and ball_rises_after(ball, arr_idx):
        return True, "image", False
    if landed_untouched:
        return False, "image", False
    return None, "none", False
