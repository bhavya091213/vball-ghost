"""Number formatting and value-conditional wording for the paper (pure helpers)."""
from __future__ import annotations

from dataclasses import dataclass, field

from vbghost.viz.results import CI

NOT_ESTIMABLE = "not estimable"


def fmt_num(x: float | None, digits: int = 1) -> str:
    return NOT_ESTIMABLE if x is None else f"{x:.{digits}f}"


def fmt_ci(ci: CI | None, digits: int = 1, unit: str = "", scale: float = 1.0) -> str:
    """``3.5 pp (95% CI 3.0 to 4.1)``; ``not estimable`` when missing."""
    if ci is None:
        return NOT_ESTIMABLE
    u = f" {unit}" if unit else ""
    e, lo, hi = ci.est * scale, ci.lo * scale, ci.hi * scale
    return f"{e:.{digits}f}{u} (95% CI {lo:.{digits}f} to {hi:.{digits}f})"


def fmt_pct(ci: CI | None, digits: int = 0) -> str:
    """Share in [0,1] as percent with CI."""
    return fmt_ci(ci, digits=digits, unit="%", scale=100.0).replace(" %", "%")


def direction_word(ci: CI | None, pos: str, neg: str, null: str = "no reliable effect") -> str:
    """Word for the direction of an effect, only if the CI excludes 0."""
    if ci is None:
        return NOT_ESTIMABLE
    if not ci.excludes_zero:
        return null
    return pos if ci.est > 0 else neg


MODEL_INTERNAL = " under the model's own assumptions (a model-internal estimate, not an observed dig rate)"


def gain_sentence(ci: CI | None, what: str, scope: str = MODEL_INTERNAL) -> str:
    """Conditional sentence for an improvement in percentage points.

    ``scope`` qualifies an interval that excludes zero; by default it states that the estimate is
    model-internal, so a bare "the interval excludes zero" never appears in the paper.
    """
    if ci is None:
        return f"The {what} is not estimable from the result files."
    if not ci.excludes_zero:
        return (f"The {what} is {fmt_ci(ci, unit='pp')}; the interval includes zero, so there is "
                f"no reliable gain.")
    if ci.est > 0:
        return f"The {what} is {fmt_ci(ci, unit='pp')}; the interval excludes zero{scope}."
    return f"The {what} is {fmt_ci(ci, unit='pp')}, a reliable loss (the interval is below zero{scope})."


def fmt_spread(stats: dict[str, float] | None, digits: int = 2, unit: str = "pp") -> str:
    """``mean 2.00 pp (sd 0.17, range 1.76 to 2.23, 5 runs)``; ``not estimable`` when missing."""
    if not stats:
        return NOT_ESTIMABLE
    u = f" {unit}" if unit else ""
    runs = f", {int(stats['n_ok'])} runs" if stats.get("n_ok") else ""
    return (f"mean {stats['mean']:.{digits}f}{u} (sd {stats['sd']:.{digits}f}, range "
            f"{stats['min']:.{digits}f} to {stats['max']:.{digits}f}{runs})")


def compare_sentence(a: CI | None, b: CI | None, a_name: str, b_name: str) -> str:
    """State whether two intervals overlap (a conservative, not a formal, comparison)."""
    if a is None or b is None:
        return f"A comparison of {a_name} and {b_name} is not estimable."
    if a.lo > b.hi:
        return f"The {a_name} exceeds the {b_name} (non-overlapping 95% intervals)."
    if a.hi < b.lo:
        return f"The {a_name} is below the {b_name} (non-overlapping 95% intervals)."
    return f"The {a_name} and the {b_name} have overlapping 95% intervals; we do not rank them."


def auc_sentence(ci: CI | None, what: str) -> str:
    if ci is None:
        return f"The AUC for {what} is not estimable."
    verdict = ("better than chance" if ci.lo > 0.5 else
               "worse than chance" if ci.hi < 0.5 else "not distinguishable from chance")
    return f"The AUC for {what} is {fmt_ci(ci, digits=2)}, {verdict}."


def md_table(header: list[str], rows: list[list[str]]) -> str:
    if any(len(r) != len(header) for r in rows):
        raise ValueError("table row length does not match header")
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


@dataclass
class Ledger:
    """Records every place where prose depends on a number (for notes_for_author.md)."""

    entries: list[tuple[str, str, str, str]] = field(default_factory=list)

    def add(self, section: str, key: str, value: str, rule: str) -> str:
        self.entries.append((section, key, value, rule))
        return value

    def to_markdown(self) -> str:
        rows = [[s, f"`{k}`", v.replace("|", "/"), r] for s, k, v, r in self.entries]
        return md_table(["Section", "Source", "Value now", "Wording rule"], rows)
