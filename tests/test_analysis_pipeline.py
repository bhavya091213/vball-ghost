"""Planted-effect validation of the cue / timing / readiness analyses (synthetic data)."""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vbghost.analysis import cues as C
from vbghost.analysis import readiness as R
from vbghost.analysis import synth_cues as S
from vbghost.analysis.features import build_frame
from vbghost.analysis.figures import make_all
from vbghost.analysis.report import findings_markdown
from vbghost.analysis.timing import run_timing

OFFSETS = [-6, -5, -4, -3, -2, 0, 1]


@pytest.fixture(scope="module")
def results() -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    C.N_COEF_BOOT, R.N_BOOT = 80, 80
    data = S.make_synthetic(n=1000, n_vid=55, seed=0)
    return {"data": data, "cues": C.run_cues(data.samples),
            "timing": run_timing(data.samples, data.sequences, OFFSETS),
            "ready": R.run_readiness(data.samples)}


def _coef(res: dict[str, Any], target: str, cue: str) -> dict[str, Any]:
    return next(r for r in res["cues"]["targets"][target]["coefficients"] if r["cue"] == cue)


@pytest.mark.parametrize("key", list(S.PLANTED_WHERE))
def test_planted_where_effects_recovered(results: dict[str, Any], key: tuple[str, str]) -> None:
    target, cue = key
    r = _coef(results, target, cue)
    truth = S.PLANTED_WHERE[key] * r["step"]
    got = r["effect_per_step_m"]["value"]
    assert r["label"] == "robust"
    assert np.sign(got) == np.sign(truth)
    assert 0.6 * abs(truth) <= abs(got) <= 1.4 * abs(truth), (cue, got, truth)


def test_planted_null_cues_not_robust(results: dict[str, Any]) -> None:
    """BH controls the false-discovery RATE, not every single null: with 18 null
    (target, cue) pairs a chance flag is possible. Seed 0 has exactly one (right-arm hit
    on depth, +0.23 m, a ~2.5 SD draw), so allow at most one and never a pose angle."""
    flagged = [(t, r["cue"]) for t, v in results["cues"]["targets"].items()
               for r in v["coefficients"] if r["cue"] in S.NULL_WHERE and r["label"] == "robust"
               and (t, r["cue"]) not in S.PLANTED_WHERE]
    assert len(flagged) <= 1, flagged
    assert not any(c.endswith("_o") and "ang" in c or "twist" in c or "lean" in c
                   for _, c in flagged)


def test_family_evidence(results: dict[str, Any]) -> None:
    fam = results["cues"]["targets"]["cross_m"]["family_importance"]
    assert fam["block"]["label"] == "robust" and fam["pose"]["label"] == "robust"
    for t in ("cross_m", "arr_d"):
        assert results["cues"]["targets"][t]["family_importance"]["set"]["label"] != "robust"
    assert results["cues"]["two_d"]["reduction_m"]["lo"] > 0


def test_mostly_nan_cue_is_skipped_with_reason() -> None:
    data = S.make_synthetic(n=300, n_vid=20, seed=3)
    samples = data.samples.assign(att_torso_lean=np.nan, att_torso_lean_n=np.nan)
    X, _, _, fams, skipped = C._design(build_frame(samples), "arr_d")
    assert "NaN" in skipped["att_torso_lean_o"]
    assert "att_torso_lean_o" not in X.columns and "att_torso_lean_o" not in fams["pose"]


def test_timing_curve_rises_at_planted_onset(results: dict[str, Any]) -> None:
    info = results["timing"]["information"]
    for target in ("cross_m", "arr_d"):
        pose = {p["offset"]: p for p in info["curves"][target]["pose"]}
        assert all(pose[t]["label"] != "robust" for t in (-6, -5, -4))
        assert all(pose[t]["label"] == "robust" for t in (-3, -2, 0))
        assert info["earliest_offset"][target]["pose"] == S.POSE_ONSET
        ball = {p["offset"]: p for p in info["curves"][target]["ball"]}
        assert ball[0]["label"] != "robust" and ball[1]["label"] == "robust"


def test_digger_onset_and_direction(results: dict[str, Any]) -> None:
    dg = results["timing"]["diggers"]
    assert dg["onset"]["median_offset"] == S.DIGGER_ONSET + 1
    assert dg["first_correct_offset"] in (S.DIGGER_ONSET + 1, S.DIGGER_ONSET + 2)
    pre = [d for d in dg["direction"] if d["offset"] < S.DIGGER_ONSET]
    assert all(d["label"] != "robust" for d in pre)


def test_readiness_planted_and_null(results: dict[str, Any]) -> None:
    ors = {r["variable"]: r for r in results["ready"]["nearest_digger"]["odds_ratios"]}
    expect = {"crouch": S.LOGIT_PER_CROUCH, "wrist_rel_hip": S.LOGIT_PER_WRIST,
              "toward": S.LOGIT_PER_TOWARD}
    for var, beta in expect.items():
        r = ors[var]
        truth = np.exp(beta * r["step"])
        assert r["label"] == "robust", var
        assert abs(np.log(r["or_per_step"]) - np.log(truth)) < 0.5 * abs(np.log(truth)), var
    for v in ("nearest_digger", "per_digger"):
        for r in results["ready"][v]["odds_ratios"]:
            if r["variable"] in S.NULL_READY:
                assert r["label"] != "robust", (v, r["variable"])


def test_readiness_degrades_without_columns(results: dict[str, Any]) -> None:
    res = R.run_readiness(results["data"].samples.drop(columns=["flight_frames"]))
    assert "skipped" in res


def test_figures_and_findings(results: dict[str, Any], tmp_path: Path) -> None:
    paths = make_all(results["cues"], results["timing"], results["ready"], tmp_path,
                     [("cross_m", "att_shoulder_ang_o"), ("arr_d", "att_reach_rel")])
    assert len(paths) == 10 and all(Path(p).stat().st_size > 1000 for p in paths)
    md = findings_markdown(results["cues"], results["timing"], results["ready"], "test", paths)
    assert "shoulder line rotated towards cross-court" in md and "Caveats" in md


def test_restrict_usable_reindexes_sequences_and_uses_n_angles() -> None:
    import pandas as pd

    from vbghost.analysis.features import restrict_usable

    data = S.make_synthetic(n=60, n_vid=6, seed=4)
    usable = pd.array(np.arange(60) % 3 != 0, dtype="boolean")
    samples = data.samples.assign(usable=usable)
    out, seq = restrict_usable(samples, data.sequences)
    assert len(out) == 40 and len(seq["row"]) == 40
    np.testing.assert_array_equal(seq["row"], np.arange(40))
    np.testing.assert_array_equal(seq["ball_px"], data.sequences["ball_px"][np.asarray(usable)])
    fr = build_frame(out)
    np.testing.assert_allclose(fr["att_sh_hip_twist_o"], fr["s"] * out["att_sh_hip_twist_n"])
