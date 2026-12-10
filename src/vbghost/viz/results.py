"""Load result files and read nested values safely (missing / skipped -> None, never a guess)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

RADII = ("0.5", "1.0", "1.5", "2.0")
DIGGERS = ("L", "M", "R")
ZONES = ("z4", "z3", "z2", "back")
ZONE_LABELS = {
    "z4": "Zone 4 attack\n(defenders' right)",
    "z3": "Zone 3 attack\n(middle)",
    "z2": "Zone 2 attack\n(defenders' left)",
    "back": "Back-row attack\n(behind 3 m line)",
    "all": "All attacks",
}
ZONE_SHORT = {"z4": "zone 4", "z3": "zone 3", "z2": "zone 2", "back": "back row", "all": "all"}


@dataclass(frozen=True)
class CI:
    """Point estimate with a confidence interval."""

    est: float
    lo: float
    hi: float

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0

    def excludes(self, value: float) -> bool:
        return self.lo > value or self.hi < value


@dataclass(frozen=True)
class Results:
    root: Path
    analysis_dir: Path
    ghosts: pd.DataFrame | None
    metrics: Mapping[str, Any]
    cues: Mapping[str, Any] | None
    timing: Mapping[str, Any] | None
    readiness: Mapping[str, Any] | None
    findings: str | None


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"cannot parse {path}: {exc}") from exc


def load_results(root: str | Path, analysis_dir: str | Path | None = None,
                 require_ghosts: bool = True) -> Results:
    """Load ``metrics.json`` (required), ``ghosts.parquet`` and the optional analysis files."""
    root_p = Path(root)
    if not root_p.is_dir():
        raise FileNotFoundError(f"results directory not found: {root_p}")
    metrics = _read_json(root_p / "metrics.json")
    if metrics is None:
        raise FileNotFoundError(f"metrics.json missing in {root_p}")
    gpath = root_p / "ghosts.parquet"
    if require_ghosts and not gpath.exists():
        raise FileNotFoundError(f"ghosts.parquet missing in {root_p}")
    ghosts = pd.read_parquet(gpath) if gpath.exists() else None
    adir = Path(analysis_dir) if analysis_dir else root_p / "analysis"
    fpath = adir / "findings.md"
    return Results(
        root=root_p, analysis_dir=adir, ghosts=ghosts, metrics=metrics,
        cues=_read_json(adir / "cues.json"), timing=_read_json(adir / "timing.json"),
        readiness=_read_json(adir / "readiness.json"),
        findings=fpath.read_text(encoding="utf-8") if fpath.exists() else None,
    )


def get(obj: Any, path: str | tuple[str, ...], default: Any = None) -> Any:
    """Nested lookup by a dotted path or a tuple of keys (use a tuple when keys contain dots,
    e.g. radii ``"1.0"``); list indices allowed. Missing -> ``default``."""
    cur = obj
    parts = path.split(".") if isinstance(path, str) else path
    for part in parts:
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif isinstance(cur, (list, tuple)) and part.lstrip("-").isdigit() and -len(cur) <= int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return default
    return cur


def skipped_reason(obj: Any) -> str | None:
    """Reason string if a section is missing or marked ``{"skipped": ...}``."""
    if obj is None:
        return "section missing from the result files"
    if isinstance(obj, Mapping) and "skipped" in obj:
        return str(obj["skipped"])
    return None


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def as_ci(obj: Any) -> CI | None:
    """Read ``{est|value, lo, hi}``; None when any part is missing or non-finite."""
    if not isinstance(obj, Mapping) or skipped_reason(obj):
        return None
    est = obj.get("est", obj.get("value"))
    lo, hi = obj.get("lo"), obj.get("hi")
    if not all(_finite(v) for v in (est, lo, hi)):
        return None
    return CI(float(est), float(lo), float(hi))


def as_float(x: Any) -> float | None:
    return float(x) if _finite(x) else None
