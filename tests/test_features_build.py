from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import synth_scene as S
from vbghost.features.build import build_sample
from vbghost.features.dataset import build_all, write_outputs
from vbghost.features.qa import qa_summary


@pytest.mark.parametrize("side", ["left", "right"])
def test_positions_roles_and_attacker(side):
    row, seq = build_sample(S.make_clip(side))
    assert row["usable"] and row["unusable_reason"] == "" and row["roles_valid"]
    assert row["c"] == 20 and row["contact_method"] == "velocity_change"
    assert (row["att_d"], row["att_w"]) == pytest.approx(S.ATTACKER, abs=1e-6)
    assert row["att_idx"] == 17  # take-off: last floor frame before the jump
    assert row["att_vd"] == pytest.approx(0.15, abs=1e-6) and row["att_vw"] == pytest.approx(0, abs=1e-6)
    assert row["n_block"] == 2
    ws = [b[1] for b in S.BLOCKERS]
    assert row["block_w_mean"] == pytest.approx(np.mean(ws))
    assert row["block_rel_w"] == pytest.approx(np.mean(ws) - S.ATTACKER[1])
    assert row["block_span"] == pytest.approx(max(ws) - min(ws))
    for k in "LMR":  # ordered by w, positions exact, standing still
        assert (row[f"dig{k}_d"], row[f"dig{k}_w"]) == pytest.approx(S.DIGGERS[k], abs=1e-6)
        assert (row[f"dig{k}_d_m5"], row[f"dig{k}_w_m5"]) == pytest.approx(S.DIGGERS[k], abs=1e-6)
        assert row[f"dig{k}_speed"] == pytest.approx(0, abs=1e-9)
        assert row[f"dig{k}_crouch"] == pytest.approx(50 / 80)
    assert row["digL_w"] < row["digM_w"] < row["digR_w"]
    assert (row["off0_d"], row["off0_w"]) == pytest.approx(S.OFF, abs=1e-6)
    assert np.isnan(row["off1_d"])
    assert row["att_reach_rel"] > 1.0  # ball above the airborne attacker's head
    assert row["att_pose_conf"] == pytest.approx(0.9)
    assert seq["dig_dw"].shape == (3, 20, 2)
    np.testing.assert_allclose(seq["dig_dw"][1, 0], S.DIGGERS["M"], atol=1e-4)
    assert np.isfinite(seq["att_kpts"][10]).all()  # offset 0 = frame c


def test_att_kpts_mirrored_for_right_attacks():
    _, s_l = build_sample(S.make_clip("left"))
    _, s_r = build_sample(S.make_clip("right"))
    # the synthetic skeleton is symmetric about the box centre, so x mirrors to itself;
    # check the normalisation instead: nose x at 0.5 of the box width in both
    assert s_l["att_kpts"][10, 0, 0] == pytest.approx(0.5, abs=1e-5)
    assert s_r["att_kpts"][10, 0, 0] == pytest.approx(0.5, abs=1e-5)
    assert s_l["att_kpts"][10, 9, 0] == pytest.approx(1 - s_r["att_kpts"][10, 9, 0], abs=1e-5)


def test_missing_inputs_keep_row():
    clip = S.make_clip("left")
    row, seq = build_sample(replace(clip, court=None, next_outcome="kill"))
    assert not row["usable"] and row["unusable_reason"] == "no_court"
    assert row["dug"] is False and row["dug_source"] == "next_clip"
    assert np.isnan(seq["dig_dw"]).all()
    row, _ = build_sample(replace(clip, court={**clip.court, "ok": np.zeros(41, bool)}))
    assert "court_bad" in row["unusable_reason"]
    row, _ = build_sample(replace(clip, tracks=None, ball=np.full((41, 2), np.nan)))
    assert row["unusable_reason"] == "no_ball_at_contact;no_tracks"
    row, _ = build_sample(replace(clip, pose=None))
    assert row["usable"] and np.isnan(row["att_shoulder_ang"]) and row["att_arm_side"] is None


def test_build_all_write_and_qa(tmp_path):
    clips = [S.make_clip("left"), S.make_clip("right", "digM"),
             replace(S.make_clip("left"), court=None)]
    df, seqs = build_all(clips)
    assert len(df) == 3 and df["usable"].tolist() == [True, True, False]
    assert str(df["dug"].dtype) == "boolean"
    assert seqs["att_kpts"].shape == (3, 20, 17, 3) and seqs["row"].tolist() == [0, 1, 2]
    pq, npz = write_outputs(df, seqs, tmp_path)
    back = pd.read_parquet(pq)
    assert len(back) == 3 and "digM_d" in back.columns
    assert np.load(npz)["dig_dw"].shape == (3, 3, 20, 2)
    text = qa_summary(df)
    assert "no_court" in text and "inside the defending half: 1.000" in text


def test_court_quality_gate():
    clip = S.make_clip("left")
    ok_c = np.ones(41, bool)
    ok_c[20] = False
    row, _ = build_sample(replace(clip, court={**clip.court, "ok": ok_c}))
    assert row["unusable_reason"] == "court_not_ok_at_c" and not row["court_ok"]
    low = {**clip.court, "score": np.full(41, 0.9), "ref_score": np.float64(0.3)}
    row, _ = build_sample(replace(clip, court=low))
    assert row["unusable_reason"] == "court_low_score"
    assert row["court_score"] == pytest.approx(0.3) and row["court_frame_score"] == pytest.approx(0.9)
    row, _ = build_sample(replace(clip, court=low), min_court_score=0.25)
    assert row["usable"]
    df, _ = build_all([replace(clip, court=low)], min_court_score=0.25)
    assert bool(df["usable"].iloc[0])


def test_arrival_plausibility_gate():
    from vbghost.features.arrival import Arrival, gate_arrival
    a = Arrival(25, "reversal", np.array([2.0, -16.7]), "good", False, None, "none",
                True, False, False)
    g = gate_arrival(a)
    assert g.out_of_bounds and g.quality == "none" and np.isnan(g.dw).all()
    assert a.quality == "good" and np.isfinite(a.dw).all()  # input not mutated
    ok = replace(a, dw=np.array([-4.0, 5.0]))
    assert gate_arrival(ok) is ok
