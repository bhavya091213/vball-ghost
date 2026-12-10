"""Light tests for the pure helpers of the reporting layer (vbghost.viz)."""
from __future__ import annotations

import copy

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from vbghost.viz import evidence as ev
from vbghost.viz import fig_court, fig_evidence, fig_stats
from vbghost.viz.examples import canonical_to_image
from vbghost.viz.fmt import (Ledger, compare_sentence, direction_word, fmt_ci, fmt_spread, gain_sentence,
                             md_table)
from vbghost.viz.paper_render import fill_template, markdown_to_html
from vbghost.viz.paper_controls import controls_section, leak_section, robustness_section
from vbghost.viz.paper_evidence import conclusion_text, realised_supports_gain, sober_reading
from vbghost.viz.results import CI, as_ci, get, skipped_reason
from vbghost.viz.summaries import (attach_court_score, density_grid, example_tiers, radius_key,
                                  select_examples, zone_mean_positions)


def _ghosts(n: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = {"vid": np.arange(n) % 4, "clip": np.arange(n) + 100, "zone": ["z4", "z2"] * (n // 2),
            "arr_quality": ["good", "approx"] * (n // 2), "arrival_usable": [True] * n,
            "arr_d": rng.uniform(1, 8, n), "arr_w": rng.uniform(0, 9, n),
            "improve_1.0": np.linspace(0.0, 0.07, n), "court_score": [0.7] * n}
    for k, w0 in zip("LMR", (2.0, 4.5, 7.0)):
        rows[f"dig{k}_d"] = np.full(n, 5.0)
        rows[f"dig{k}_w"] = np.full(n, w0)
        rows[f"dig{k}_d_ghost_1.0"] = np.full(n, 4.5)
        rows[f"dig{k}_w_ghost_1.0"] = np.full(n, w0 + 0.5)
    return pd.DataFrame(rows)


METRICS = {"improvement": {"1.0": {"honest": {"mean_pp": {"est": 3.0, "lo": 2.0, "hi": 4.0}},
                                   "naive": {"mean_pp": {"est": 5.0, "lo": 4.5, "hi": 5.5}}}},
           "role_moves": {"all": {"n": 5, "digL": {"mean_dd": {"est": 0.1, "lo": -0.1, "hi": 0.3},
                                                   "mean_dw": {"est": 0.4, "lo": 0.2, "hi": 0.6}}}}}


def test_get_handles_dotted_keys_and_missing():
    assert get(METRICS, ("improvement", "1.0", "honest", "mean_pp", "est")) == 3.0
    assert get(METRICS, "improvement.1.0.honest") is None  # dotted radius needs a tuple
    assert get({"a": [1, 2]}, "a.1") == 2
    assert get(None, "x", "d") == "d"


def test_as_ci_and_skipped():
    assert as_ci({"value": 1.0, "lo": 0.5, "hi": 2.0}) == CI(1.0, 0.5, 2.0)
    assert as_ci({"est": 1.0, "lo": float("nan"), "hi": 2.0}) is None
    assert as_ci({"skipped": "too few"}) is None
    assert skipped_reason({"skipped": "too few"}) == "too few"
    assert skipped_reason(None).startswith("section missing")
    assert skipped_reason({"coefficients": []}) is None


def test_wording_is_conditional_on_ci():
    assert "no reliable gain" in gain_sentence(CI(1.0, -0.5, 2.0), "gain")
    assert "excludes zero under the model's own assumptions" in gain_sentence(CI(1.0, 0.5, 2.0), "gain")
    assert gain_sentence(CI(1.0, 0.5, 2.0), "gain", scope="").endswith("excludes zero.")
    assert "reliable loss" in gain_sentence(CI(-1.0, -2.0, -0.5), "gain")
    assert "not estimable" in gain_sentence(None, "gain")
    assert direction_word(CI(0.2, -0.1, 0.4), "deeper", "shorter") == "no reliable effect"
    assert direction_word(CI(-0.2, -0.4, -0.1), "deeper", "shorter") == "shorter"
    assert "do not rank" in compare_sentence(CI(1, 0, 2), CI(1.5, 1, 3), "a", "b")
    assert "exceeds" in compare_sentence(CI(5, 4, 6), CI(1, 0, 2), "a", "b")
    assert fmt_ci(CI(0.25, 0.1, 0.4), digits=0, unit="%", scale=100) == "25 % (95% CI 10 to 40)"


def test_md_table_and_ledger():
    with pytest.raises(ValueError):
        md_table(["a", "b"], [["1"]])
    led = Ledger()
    assert led.add("S", "k", "v|1", "rule") == "v|1"
    assert "v/1" in led.to_markdown()


def test_fill_template_errors_on_unknown_key():
    assert fill_template("x={{a}} y={{ b }}", {"a": "1", "b": "2"}) == "x=1 y=2"
    with pytest.raises(KeyError, match="missing_key"):
        fill_template("{{missing_key}}", {})


def test_markdown_to_html_basic_blocks(tmp_path):
    md = "# T\n\n| a | b |\n|---|---|\n| 1 | **2** |\n\n- one\n- two\n\n![cap](figures/none.png)\n\nx < y"
    html = markdown_to_html(md, tmp_path)
    assert "<h1>T</h1>" in html and "<table>" in html and "<strong>2</strong>" in html
    assert html.count("<li>") == 2 and "figure not generated" in html and "x &lt; y" in html


def test_radius_key():
    assert radius_key(1) == "1.0" and radius_key("1.5") == "1.5"
    with pytest.raises(ValueError):
        radius_key("abc")


def test_zone_means_and_no_mutation():
    df = _ghosts()
    before = df.copy()
    pos = zone_mean_positions(df, 1.0, ("z4", "all"))
    pd.testing.assert_frame_equal(df, before)
    row = pos[(pos.zone == "z4") & (pos.digger == "L")].iloc[0]
    assert row.n == 4 and row.d == pytest.approx(5.0) and row.gw == pytest.approx(2.5)


def test_density_grid_integrates_to_about_one():
    d = np.array([4.0, 5.0, np.nan])
    w = np.array([4.0, 5.0, 1.0])
    dens = density_grid(d, w, (-1.0, 10.0, -1.0, 10.0), cell=0.25, sigma=0.6)
    assert dens.sum() * 0.25**2 == pytest.approx(1.0, abs=0.02)
    assert density_grid(np.array([np.nan]), np.array([1.0]), (0, 9, 0, 9)).sum() == 0


def test_select_examples_prefers_good_quality_one_per_video():
    sel = select_examples(_ghosts(), 1.0, n=3)
    assert sel["vid"].is_unique and len(sel) == 3
    # only videos 0 and 2 have good arrivals; they come first, ranked by improvement
    assert list(sel["arr_quality"]) == ["good", "good", "approx"]
    assert sel["improve_1.0"].iloc[0] >= sel["improve_1.0"].iloc[1]


def test_tables_from_metrics():
    imp = fig_stats.improvement_table(METRICS)
    hon = imp[(imp.radius == 1.0) & (imp.kind == "honest")].iloc[0]
    assert hon.est == 3.0 and np.isnan(imp[imp.radius == 0.5].est).all()
    sh = fig_court.shift_table(METRICS["role_moves"])
    assert set(sh.axis) == {"dd", "dw"} and len(sh) == 2


def test_cue_rows_marks_controls():
    block = {"coefficients": [
        {"cue": "att_d", "unit": "m", "step": 1, "effect_per_step_m": {"value": 0.1, "lo": -0.1, "hi": 0.3}},
        {"cue": "n_block", "unit": "blockers", "step": 1, "label": "robust", "q_bh": 0.0,
         "effect_per_step_m": {"value": -0.3, "lo": -0.4, "hi": -0.2}}]}
    tab = fig_stats.cue_rows(block)
    assert list(tab.label) == ["control", "robust"]


def test_figures_survive_skipped_sections():
    metrics = copy.deepcopy(METRICS)
    for fig in (fig_stats.fig_cue_forest(None), fig_stats.fig_cue_forest({"targets": {"cross_m": {"skipped": "x"}}}),
                fig_stats.fig_improvement({}), fig_court.fig_shifts({})):
        assert fig is not None
    fig_stats.fig_improvement(metrics)
    assert metrics == METRICS


def test_canonical_to_image_roundtrip_identity():
    H = np.eye(3)  # image == world
    pts = canonical_to_image(np.array([[2.0, 3.0]]), "left", H)
    assert pts[0] == pytest.approx([11.0, 3.0])


def _summ(est: float, lo: float, hi: float, n: int = 50) -> dict:
    return {"n": n, "mean_pp": {"est": est, "lo": lo, "hi": hi}, "median_pp": est}


def _evidence_metrics(ind=(-0.4, -2.8, 2.1)) -> dict:
    by_r = {"honest": _summ(1.8, 1.4, 2.2, 900), "ghost_minus_imitation": _summ(0.36, 0.16, 0.62, 900),
            "realised_all": _summ(-2.6, -3.5, -1.9, 547), "realised_independent": _summ(*ind, 73)}
    ctrl = {"by_R": {"1.0": {k: v for k, v in by_r.items()}}, "radii": [1.0],
            "value_auc": {"est": 0.53, "lo": 0.48, "hi": 0.59}, "kernel_score_mean": {"leak": 0.0, "c": 0.0}}
    spread = {"mean": -0.07, "sd": 0.31, "min": -0.46, "max": 0.38, "values": [0.1] * 5}
    return {
        "config": {"headline_radius": 1.0, "control_radii": [1.0]},
        "summary_by_R": {"1.0": by_r},
        "improvement": {"1.0": {"honest": by_r["honest"], "naive": _summ(2.9, 2.4, 3.4)}},
        "ghost_minus_imitation": {"1.0": {**by_r["ghost_minus_imitation"], "imitation_share_of_gain": 0.81}},
        "imitation_vs_actual": _summ(1.48, 1.1, 1.8),
        "realised_arrival": {"n_all_videos": 53, "n_independent_videos": 41},
        "value_recalibrated": {"raw": {"auc": {"est": 0.54, "lo": 0.48, "hi": 0.6},
                                       "brier": {"est": 0.114, "lo": 0.10, "hi": 0.12},
                                       "brier_base_rate": 0.097, "brier_skill": -0.18, "mean_p": 0.77,
                                       "base_rate": 0.89}},
        "controls": {"kde_uncond": ctrl, "arrival_permuted": ctrl,
                     "shuffled_all": {**ctrl, "by_R": {"1.0": {k: v for k, v in by_r.items()
                                                               if k != "ghost_minus_imitation"}}},
                     "leak_sensitivity": {"zero": ctrl, "old": ctrl}},
        "final_kernel_dug": {"leak": 0.4, "c": 0.0},
        "kernel": {"dug": {"fold_params": [{"leak": 0.2, "c": 0.0}, {"leak": 0.7, "c": -1.2}]}},
        "robustness": {"seed": {"n_ok": 5, "n_failed": 0, "by_R": {"1.0": {k: spread for k in ev.KINDS}}}},
        "shrinkage": {"1.0": {"pooled": 0.56}},
        "role_moves": {"all": {"digM": {"mean_dd": {"est": -0.59, "lo": -0.66, "hi": -0.5}},
                               "digL": {"mean_dw": {"est": 0.48, "lo": 0.42, "hi": 0.55}},
                               "digR": {"mean_dw": {"est": -0.47, "lo": -0.55, "hi": -0.4}}}},
    }


def test_evidence_accessors_and_fallbacks():
    m = _evidence_metrics()
    assert ev.gain_ci(m, "realised_independent", "1.0") == CI(-0.4, -2.8, 2.1)
    assert ev.gain_n(m, "realised_all", "1.0") == 547
    legacy = {"realised_arrival": {"by_R": {"1.0": {"independent": _summ(1.0, 0.5, 1.5)}}}}
    assert ev.gain_ci(legacy, "realised_independent", "1.0") == CI(1.0, 0.5, 1.5)
    assert ev.gain_ci({}, "honest", "1.0") is None
    assert ev.control_ci(m, "leak_zero", "honest", "1.0") == CI(1.8, 1.4, 2.2)
    assert ev.control_radii(m) == ["1.0"]
    assert ev.robust_stats(m, "seed", "honest", "1.0")["n_ok"] == 5
    assert ev.robust_stats(m, "video_bootstrap", "honest", "1.0") is None
    tab = ev.evidence_table(m)
    assert len(tab) == 4 * 4 and tab[tab.radius == 0.5].est.isna().all()


def test_fmt_spread():
    assert fmt_spread(None) == "not estimable"
    s = fmt_spread({"mean": 2.0, "sd": 0.17, "min": 1.76, "max": 2.23, "n_ok": 5})
    assert s == "mean 2.00 pp (sd 0.17, range 1.76 to 2.23, 5 runs)"


def test_conclusion_is_conditional_on_realised_independent():
    led = Ledger()
    neg = conclusion_text(_evidence_metrics(), "1.0", led, "S")
    assert "do not show that ghost positions would dig more balls" in neg
    assert "0.59 m shallower" in neg and "pinch the wings" in neg and "81%" in neg and "0.56" in neg
    pos_m = _evidence_metrics(ind=(2.0, 0.5, 3.5))
    assert realised_supports_gain(pos_m, "1.0")
    assert "do not show" not in conclusion_text(pos_m, "1.0", led, "S")
    missing = _evidence_metrics()
    del missing["summary_by_R"]["1.0"]["realised_independent"]
    assert "not estimable" in conclusion_text(missing, "1.0", led, "S")


def test_sober_reading_order_and_caveats():
    paras = sober_reading(_evidence_metrics(), "1.0", Ledger(), "S")
    assert len(paras) == 6 and "model-internal" in paras[0]
    assert "not stable" in paras[1] and "biased towards the actual positions" in paras[2]
    assert "Brier" in paras[3] and "does not need attack context" in paras[4]
    assert paras[5].startswith("**Conclusion.**")


def test_controls_leak_robustness_tables():
    m, led = _evidence_metrics(), Ledger()
    c = controls_section(m, led)
    assert "context-free arrival" in c and "does not test whether attack context matters" in c
    lk = leak_section(m, led)
    assert "still at its bound of 0" in lk and "0.20 to 0.70" in lk and "1/2" in lk
    assert "not a small floor" in lk
    assert "Seed reruns" in robustness_section(m, led)
    assert "not available" in controls_section({}, led)


def test_example_tiers_and_fallback():
    df = _ghosts()
    df.loc[df.vid == 0, "court_score"] = 0.3  # good arrival but poor calibration -> tier 1
    tiers = example_tiers(df)
    assert set(tiers[df.vid == 0]) == {1} and set(tiers[df.vid == 2]) == {0}
    assert set(tiers[df.arr_quality == "approx"]) == {2}
    sel = select_examples(df, 1.0, n=3)
    assert list(sel.vid)[0] == 2 and len(sel) == 3
    no_cs = _ghosts().drop(columns=["court_score"])
    assert set(example_tiers(no_cs)) == {1, 2}  # missing column never passes


def test_attach_court_score_joins_without_mutation():
    df = _ghosts().drop(columns=["court_score"])
    before = df.copy()
    samples = pd.DataFrame({"vid": df["vid"], "clip": df["clip"], "court_score": 0.9})
    out = attach_court_score(df, samples)
    pd.testing.assert_frame_equal(df, before)
    assert (out.court_score == 0.9).all()
    assert "court_score" not in attach_court_score(df, None).columns


def test_evidence_figure_survives_missing_blocks():
    assert fig_evidence.fig_evidence({}) is not None
    assert fig_evidence.fig_evidence(_evidence_metrics()) is not None
