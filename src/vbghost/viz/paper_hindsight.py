"""Section 8 (Hindsight gaps on missed balls): how far the nearest digger was from the landing."""
from __future__ import annotations

from typing import Callable

import numpy as np

from vbghost.viz.fmt import NOT_ESTIMABLE, Ledger, fmt_ci, fmt_pct, md_table
from vbghost.viz.hindsight import (SHIFTS, WITHIN, AuditedLandings, GapSummary, audited_landings,
                                   load_hindsight, load_miss_clips, summarise)
from vbghost.viz.results import Results

SEC = "8 Hindsight gaps"
TITLE = "## 8 Hindsight gaps on missed balls"


def hindsight_summaries(res: Results) -> tuple[GapSummary | None, GapSummary | None, AuditedLandings | None]:
    """(primary set, strict subset, audit info).

    With ``floor_audit.csv``: primary = floor_untouched + floor_after_touch, strict = floor_untouched.
    Without it: primary = the automatic floor selection, strict = None.
    """
    df = load_hindsight(res.root)
    if df is None:
        return None, None, None
    aud = audited_landings(df, res.root)
    if not aud.audited:
        return summarise(aud.before, "automatic floor flag (not audited)"), None, aud
    return (summarise(aud.primary, "untouched + after touch (primary)"),
            summarise(aud.strict, "untouched only (strict)"), aud)


def _table(rows: list[GapSummary]) -> str:
    head = ["Subset", "n (videos)", "Median gap"] + [f"Within {r:g} m" for r in WITHIN]
    body = [[s.label, f"{s.n} ({s.n_vid})", fmt_ci(s.median, 2, "m")]
            + [fmt_pct(s.within[r]) for r in WITHIN] for s in rows]
    return md_table(head, body)


def _shift_table(s: GapSummary) -> str:
    body = [[f"{r:g} m", fmt_pct(s.closed[r]), fmt_ci(s.remaining[r], 2, "m")] for r in SHIFTS]
    return md_table(["Shift cap R", "Landings fully closed (gap <= R)", "Median gap left after shift"], body)


def summary_sentence(s: GapSummary | None) -> str:
    if s is None:
        return f"hindsight gaps: {NOT_ESTIMABLE}"
    return (f"on the {s.n} balls that, by eye, landed on the floor inside the court (a small sample), the "
            f"nearest digger stood a "
            f"median {s.median.est:.2f} m from the landing, and a shift of at most 1 m would have "
            f"put a digger on the landing spot in {100 * s.closed[1.0].est:.0f}% of them "
            f"(95% CI {100 * s.closed[1.0].lo:.0f} to {100 * s.closed[1.0].hi:.0f}%)")


def _audit_text(full: GapSummary, aud: AuditedLandings) -> str:
    v, n_all = aud.verdicts, len(aud.before)
    if not aud.audited:
        return ("**Warning: the by-eye floor audit (`floor_audit.csv`) was not found, so the numbers below use "
                "the automatic floor flag (`arr_floor`) without checking and are likely too optimistic.** "
                f"The selection is every clip whose arrival is flagged as a floor landing inside the defending "
                f"half court (0-9 m deep, 0-9 m wide): {full.n} balls from {full.n_vid} videos.")
    return (f"The automatic floor flag (`arr_floor`, arrival inside the defending half court, 0-9 m deep and "
            f"wide) selects {n_all} clips. We audited these {aud.n_audited} clips by eye. Verdicts: "
            f"{v.get('floor_untouched', 0)} floor, untouched; {v.get('floor_after_touch', 0)} floor after a "
            f"touch; {v.get('dug', 0)} dug; {v.get('blocked_or_other', 0)} blocked or other; "
            f"{v.get('unclear', 0)} unclear. So {v.get('dug', 0)} of the {n_all} flagged clips were in fact dug "
            f"and {v.get('unclear', 0)} could not be decided. The unaudited figure (before audit) was a median "
            f"gap of {aud_before_median(aud)} m on all {n_all}; it should not be used. The analysis set is "
            f"the {full.n} clips from {full.n_vid} videos judged to be floor balls, untouched or after a touch "
            "(primary); the strict subset keeps only balls nobody touched. The samples are small, so all "
            "intervals are wide.")


def aud_before_median(aud: AuditedLandings) -> str:
    return f"{float(np.median(aud.before.gap)):.2f}"


def hindsight_markdown(res: Results, led: Ledger, fig: Callable[[str, str], str]) -> str:
    full, strict, aud = hindsight_summaries(res)
    if full is None:
        led.add(SEC, "ghosts_hindsight.parquet", NOT_ESTIMABLE, "file missing or < 5 floor landings")
        return (f"{TITLE}\n\nHindsight gaps: {NOT_ESTIMABLE} "
                "(ghosts_hindsight.parquet missing or too few landings).")
    led.add(SEC, "audited floor landings (primary)", str(full.n), "n reported; by-eye audit" if aud.audited
            else "automatic flag, NOT audited")
    led.add(SEC, "median nearest-digger gap", fmt_ci(full.median, 2, "m"), "descriptive, video bootstrap")
    led.add(SEC, "share closed by <= 1 m", fmt_pct(full.closed[1.0]), "upper bound, uses the outcome")
    miss = load_miss_clips(res.root)
    miss_s = ("" if miss is None else
              f" The clip list of missed balls used for the companion reel (`miss_clips.csv`) has {len(miss)} "
              f"clips, {int(miss.reliable_landing.sum())} with a reliable landing.")
    rows = [x for x in (full, strict) if x is not None]
    return "\n\n".join([
        TITLE,
        "**This section uses hindsight.** It looks up where the ball actually landed and asks how far the "
        "nearest digger was from that spot at attack contact. It is an upper bound on what better "
        "positioning could have saved, not a prediction: no digger could have known the landing spot "
        "at contact (Section 7), and a digger who moved would also have changed the attacker's choice.",
        _audit_text(full, aud) + miss_s,
        _table(rows),
        f"*Remaining gap after a shift of at most R metres* (primary set, n = {full.n}; the nearest digger "
        "moves straight towards the landing):",
        _shift_table(full),
        fig("hindsight_gap_ecdf", "Distance from each audited floor landing to the nearest digger at contact "
            "(grey), and the distance left if that digger had moved at most R m towards it (red, "
            "R = 0.5-2 m). Hindsight: uses the observed landing."),
        "Reading: " + summary_sentence(full) + ". Because the shift is aimed at the known landing, these "
        "shares are the most that any positioning rule restricted to R metres could achieve on these "
        "balls; the read-based rule of Section 7.5, which does not know the landing, recovers only a "
        "small part of it.",
    ])
