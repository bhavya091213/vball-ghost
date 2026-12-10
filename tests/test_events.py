import numpy as np
import pandas as pd
import pytest

from conftest import needs_extras
from vbghost.events.contact import estimate_contact, interpolate_gaps
from vbghost.events.outcome import ball_post_contact, classify_transition, next_clip_outcome
from vbghost.events.roles import assign_roles


def _spike_ball(contact=22, v_in=(2.0, -3.0), v_out=(15.0, 12.0)):
    b = np.zeros((41, 2))
    b[contact] = [500, 200]
    for i in range(41):
        dt = i - contact
        b[i] = b[contact] + np.array(v_in if dt < 0 else v_out) * dt
    return b


def test_contact_kink():
    est = estimate_contact(_spike_ball(22))
    assert est.index == 22 and est.method == "velocity_change"
    np.testing.assert_allclose(est.v_pre, [2, -3])
    np.testing.assert_allclose(est.v_post, [15, 12])


def test_contact_with_gap_and_window():
    b = _spike_ball(18)
    b[19] = np.nan
    assert estimate_contact(b).index == 18
    assert estimate_contact(_spike_ball(5)).method == "fallback"  # outside window


def test_contact_fallback():
    est = estimate_contact(np.full((41, 2), np.nan))
    assert est.index == 20 and est.method == "fallback" and np.isnan(est.v_pre).all()
    line = _spike_ball(20, v_in=(3, 3), v_out=(3, 3))
    assert estimate_contact(line).method == "fallback"
    with pytest.raises(ValueError):
        estimate_contact(np.zeros((40, 2)))


def test_interpolate_gaps_no_mutation():
    b = np.array([[0.0, 0], [np.nan, np.nan], [2, 2], [np.nan, np.nan], [np.nan, np.nan],
                  [np.nan, np.nan], [6, 6]])
    out = interpolate_gaps(b, 2)
    np.testing.assert_allclose(out[1], [1, 1])
    assert np.isnan(out[3:6]).all() and np.isnan(b[1]).all()


def test_classify_transition():
    assert classify_transition("left", "r_pass", 50, 150) == "dug"
    assert classify_transition("left", "r_spike", 50, 150) == "dug"
    assert classify_transition("left", "l_winpoint", 50, 150) == "kill"
    assert classify_transition("left", "r_winpoint", 50, 150) == "attack_error_or_block"
    assert classify_transition("right", "l-set", 50, 150) == "dug"
    assert classify_transition("left", "l_pass", 50, 150) == "blocked_or_covered"
    assert classify_transition("right", "r-spike", 40, 150) == "blocked_or_covered"
    assert classify_transition("left", "r_pass", 500, 150) == "terminal_unknown"
    assert classify_transition("left", None, None, 150) == "terminal_unknown"
    with pytest.raises(ValueError):
        classify_transition("left", "x_pass", 10, 150)


def _outcomes(clips, **kw):
    out = next_clip_outcome(clips, **kw)
    return dict(zip(zip(out["vid"], out["clip"]), out["outcome"].astype(str))), out


def test_next_clip_outcome():
    clips = pd.DataFrame({
        "vid": [1, 1, 1, 1, 2, 2],
        "clip": [100, 160, 400, 450, 10, 900],
        "group_activity": ["l_spike", "r_pass", "r-spike", "r_winpoint", "l_spike", "l_winpoint"],
    })
    before = clips.copy()
    got, out = _outcomes(clips, max_gap=150)
    pd.testing.assert_frame_equal(clips, before)
    # (2, 10): terminal, standalone l_winpoint 890 frames later -> attacker won
    assert got == {(1, 100): "dug", (1, 400): "kill", (2, 10): "kill"}
    assert out.loc[out["clip"] == 100, "gap"].item() == 60
    assert isinstance(out["outcome"].dtype, pd.CategoricalDtype)
    src = dict(zip(out["clip"], out["outcome_source"]))
    assert src == {100: "rally_next", 400: "winpoint", 10: "winpoint_standalone"}
    with pytest.raises(ValueError):
        next_clip_outcome(clips.drop(columns="vid"))


def test_terminal_spike_from_next_rally_receiver():
    clips = pd.DataFrame({
        "vid": [1] * 9,
        "clip": [100, 130, 1000, 1040, 1800, 1830, 9000, 9500, 9520],
        "group_activity": ["r_pass", "l_spike",      # rally 1 ends on an l_spike
                           "r_pass", "r_spike",      # right receives -> left won: kill
                           "l_set", "l_spike",       # rally 3 ends on l_spike
                           "l_pass",                 # 7170 frames later: too far
                           "r_spike", "l_winpoint"],  # in-rally winpoint
    })
    got, out = _outcomes(clips)
    assert got[(1, 130)] == "kill"
    assert got[(1, 1040)] == "kill"  # next rally (1800) received by left -> right won
    assert got[(1, 1830)] == "terminal_unknown"
    assert got[(1, 9500)] == "attack_error_or_block"  # left (defenders) won the point
    row = out.set_index("clip")
    assert row.loc[130, "outcome_source"] == "next_rally"
    assert row.loc[130, "outcome_conf"] == pytest.approx(0.95)  # opened by a pass
    assert row.loc[1040, "outcome_conf"] == pytest.approx(0.8)  # opened by a set
    assert row.loc[1830, "outcome_source"] == "none" and row.loc[1830, "terminal"]
    assert row.loc[130, "winner_next_rally"] == "left"
    assert pd.isna(row.loc[9500, "winner_next_rally"])


def test_winpoint_and_next_rally_disagree_lowers_confidence():
    clips = pd.DataFrame({"vid": [1, 1, 1], "clip": [100, 150, 800],
                          "group_activity": ["l_spike", "l_winpoint", "l_pass"]})
    _, out = _outcomes(clips)
    assert out["outcome"].astype(str).item() == "kill"  # the winpoint wins
    assert out["outcome_conf"].item() == pytest.approx(0.5)
    assert out["winner_winpoint"].item() == "left"
    assert out["winner_next_rally"].item() == "right"


def test_next_clip_outcome_empty_and_no_spikes():
    clips = pd.DataFrame({"vid": [1, 1], "clip": [10, 40], "group_activity": ["l_pass", "l_set"]})
    out = next_clip_outcome(clips)
    assert len(out) == 0 and "outcome" in out.columns


def _boxes(n=2):
    bx = np.full((n, 41, 4), np.nan)
    return bx


def test_ball_arrival_near_defender():
    ball = np.array([[100.0 + 10 * i, 100.0 + 10 * i] for i in range(41)])
    bx = _boxes(2)
    bx[0, 10:30] = [350, 350, 380, 420]  # ball at i=25 -> (350,350)
    bx[1, 10:30] = [0, 0, 10, 10]
    res = ball_post_contact(ball, 20, bx, np.array([5, 7]), np.array([True, False]))
    assert res.reason == "near_defender" and res.nearest_track == 5
    assert res.index in (24, 25) and res.nearest_dist >= 0


def test_ball_arrival_reversal_and_lost():
    ball = np.array([[300.0, 100 + 8 * min(i, 26) - 8 * max(i - 26, 0)] for i in range(41)])
    bx = _boxes(1)
    bx[0, 10:30] = [0, 0, 10, 10]
    res = ball_post_contact(ball, 20, bx, np.array([3]))
    assert res.reason == "reversal" and res.index == 26 and res.nearest_track == 3
    ball2 = ball.copy()
    ball2[24:] = np.nan
    res2 = ball_post_contact(ball2, 20, bx, np.array([3]))
    assert res2.reason == "lost_visibility" and res2.index == 23
    np.testing.assert_allclose(res2.point, ball2[23])
    straight = np.array([[300.0, 10.0 + i] for i in range(41)])
    assert ball_post_contact(straight, 20, bx, np.array([3])).reason == "end_of_clip"
    nan_ball = np.full((41, 2), np.nan)
    assert ball_post_contact(nan_ball, 20, bx, np.array([3])).reason == "no_ball"


def _team(attack_from="left"):
    # attackers on left half (X<9), defenders on right half (X>=9)
    xy = np.array([
        [8.0, 4.0],   # 0 attacker spiking
        [7.0, 2.0],   # 1 attacking teammate
        [3.0, 5.0],   # 2 attacking back row
        [9.5, 4.0],   # 3 blocker by distance
        [10.0, 6.0],  # 4 labelled blocking
        [11.0, 1.0],  # 5 near-net non-blocker (setter) - not a digger
        [16.0, 1.5],  # 6 digger near camera sideline (Y small) -> w small -> left
        [15.0, 4.5],  # 7 digger middle
        [16.0, 8.0],  # 8 digger far sideline -> right
        [np.nan, np.nan],  # 9 missing
    ])
    acts = ["spiking", "moving", "standing", "standing", "blocking", "standing",
            "standing", "standing", "standing", "standing"]
    return xy, acts


def test_assign_roles_left_attack():
    xy, acts = _team()
    r = assign_roles(xy, "left", acts, ball_xy=np.array([8.5, 4.0]))
    assert r.valid and r.reason == "ok"
    assert r.attacker == 0
    assert set(r.blockers) == {3, 4}
    assert r.diggers == (6, 7, 8)
    assert 9 not in r.attacking + r.defending


def test_assign_roles_right_attack_mirrored_court():
    xy, acts = _team()
    rot = np.c_[18 - xy[:, 0], 9 - xy[:, 1]]  # rotate scene 180 deg: attack from right
    r = assign_roles(rot, "right", acts)
    assert r.valid and r.diggers == (6, 7, 8)  # same left/middle/right after rotation


def test_assign_roles_attacker_fallback_and_invalid():
    xy, acts = _team()
    acts2 = ["standing"] * len(acts)
    r = assign_roles(xy, "left", acts2, ball_xy=np.array([3.2, 5.0]))
    assert r.attacker == 2  # nearest the ball
    assert assign_roles(xy, "left", acts2).attacker == 0  # nearest the net
    few = xy.copy()
    few[[7, 8]] = np.nan
    bad = assign_roles(few, "left", acts)
    assert not bad.valid and "digger" in bad.reason and len(bad.diggers) == 2
    with pytest.raises(ValueError):
        assign_roles(xy, "left", acts[:3])


@needs_extras
@pytest.mark.real_extras
@pytest.mark.parametrize("vid,clip", [(0, 13286), (0, 13336), (0, 13361)])
def test_real_contact_and_arrival(vid, clip):
    from vbghost.io.ball import load_ball
    from vbghost.io.tracks import load_tracks

    ball, tr = load_ball(vid, clip), load_tracks(vid, clip)
    est = estimate_contact(ball)
    assert 14 <= est.index <= 26
    arr = ball_post_contact(ball, est.index, tr.boxes, tr.track_ids)
    assert est.index <= arr.index <= 40
    assert arr.reason in ("reversal", "near_defender", "lost_visibility", "end_of_clip", "no_ball")


def test_next_clip_outcome_collapses_duplicate_clips():
    # Real data: the same spike annotated twice 5 frames apart; both must see the dig.
    clips = pd.DataFrame({"vid": [3, 3, 3, 3], "clip": [100, 105, 125, 900],
                          "group_activity": ["l_spike", "l_spike", "r_pass", "l_spike"]})
    out = next_clip_outcome(clips, max_gap=200)
    assert out["outcome"].astype(str).tolist() == ["dug", "dug", "terminal_unknown"]
    assert out["dup_of_prev"].tolist() == [False, True, False]
    assert out["gap"].tolist()[:2] == [25, 20]


def test_assign_roles_blockers_capped_and_lateral():
    # left attack: defenders on X >= 9, d = X - 9, w = Y; attacker at w = 4
    xy = np.array([
        [8.0, 4.0],                                  # 0 attacker
        [9.3, 3.0], [9.4, 4.2], [9.6, 5.5], [9.2, 4.8],  # 1-4 four at the net near w=4
        [9.5, 8.5],                                  # 5 front-row off-blocker (lateral 4.5)
        [14.0, 1.0], [16.0, 4.5], [14.5, 8.0],       # 6-8 diggers
    ])
    acts = ["spiking"] + ["standing"] * 8
    r = assign_roles(xy, "left", acts, ball_xy=np.array([8.6, 4.0]))
    assert r.valid and r.attack_w == pytest.approx(4.0)
    assert len(r.blockers) == 3 and set(r.blockers) == {1, 2, 4}  # the 3 nearest the net
    assert r.diggers == (6, 7, 8)
    assert set(r.others) == {3, 5}  # extra near-net player and the off-blocker


def test_assign_roles_label_ranks_first_and_far_label_ignored():
    xy = np.array([[8.0, 4.0], [9.1, 4.0], [9.2, 4.5], [9.3, 3.5], [10.5, 5.0],
                   [13.5, 4.0], [14.0, 1.0], [16.0, 4.5], [14.5, 8.0]])
    acts = ["spiking", "standing", "standing", "standing", "blocking",
            "blocking", "standing", "standing", "standing"]
    r = assign_roles(xy, "left", acts)
    assert 4 in r.blockers and len(r.blockers) == 3  # labelled at d=1.5 ranks first
    assert 5 not in r.blockers  # labelled but 4.5 m from the net


def test_assign_roles_sanity_gates():
    xy, acts = _team()
    out = xy.copy()
    out[8] = [16.0, 25.0]  # far-sideline digger projected 16 m off the court
    r = assign_roles(out, "left", acts)
    assert not r.valid and "digger_out_of_bounds" in r.reason and len(r.diggers) == 3
    squashed = xy.copy()
    squashed[[6, 7, 8], 0] = [11.0, 11.5, 11.2]  # deepest digger 2.5 m from the net
    squashed[5] = [10.2, 1.0]
    r = assign_roles(squashed, "left", acts)
    assert not r.valid and "diggers_too_shallow" in r.reason
