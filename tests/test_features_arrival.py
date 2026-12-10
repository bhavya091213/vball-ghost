from dataclasses import replace

import numpy as np
import pytest

import synth_scene as S
from vbghost.features.arrival import hold_last_boxes, passes_through
from vbghost.features.build import build_sample
from vbghost.features.labels import ball_rises_after, dug_from_outcome, dug_label


@pytest.mark.parametrize("side,target", [("left", (6.5, 2.5)), ("right", (8.5, 4.0))])
def test_untouched_floor_arrival(side, target):
    row, _ = build_sample(S.make_clip(side, "floor", target=target))
    assert row["arr_reason"] == "reversal" and row["arr_idx"] == 27
    assert row["flight_frames"] == 7
    assert row["arr_quality"] == "good" and row["arr_floor"]
    assert not row["touched"]
    assert row["arr_d"] == pytest.approx(target[0], abs=1e-6)
    assert row["arr_w"] == pytest.approx(target[1], abs=1e-6)
    assert row["dug"] is False and row["dug_source"] == "image"  # next_outcome unknown


@pytest.mark.parametrize("side", ["left", "right"])
def test_dig_by_middle_back(side):
    row, _ = build_sample(S.make_clip(side, "digM"))
    assert row["arr_reason"] == "near_defender" and row["touched"]
    assert row["arr_track_role"] == "digM"
    assert (row["arr_d"], row["arr_w"]) == pytest.approx(S.DIGGERS["M"], abs=1e-6)
    assert row["arr_block_pass"]  # flew past the block without deflecting
    assert not row["arr_block_touch"]
    assert row["dug"] is True and row["dug_source"] == "image"


def test_block_touch_at_net():
    clip = S.make_clip("left", "floor")
    b = clip.ball.copy()
    blocker_box = clip.tracks.boxes[1, 22]
    hit = np.array([(blocker_box[0] + blocker_box[2]) / 2, blocker_box[1] + 5])
    b[21] = b[20] + (hit - b[20]) / 2
    b[22] = hit
    for i in range(23, 41):  # rebounds back towards the attackers and up
        b[i] = hit + np.array([-8.0, -4.0]) * (i - 22)
    row, _ = build_sample(replace(clip, ball=b))
    assert row["c"] == 20  # not the (bigger, decelerating) block deflection
    assert row["arr_block_touch"] and row["touched"]
    assert row["arr_track_role"] == "blocker" and row["flight_frames"] == 2
    assert row["arr_d"] == pytest.approx(S.BLOCKERS[0][0], abs=1e-6)


def test_hold_last_boxes_and_pass_through():
    boxes = np.full((1, 41, 4), np.nan)
    boxes[0, 10:30] = [1, 2, 3, 4]
    held = hold_last_boxes(boxes)
    assert np.isnan(boxes[0, 35]).all()  # input untouched
    np.testing.assert_array_equal(held[0, 40], [1, 2, 3, 4])
    assert np.isnan(held[0, 5]).all()
    line = np.stack([np.arange(41.0) * 5, np.arange(41.0) * 3], axis=1)
    assert passes_through(line, 20) is True
    bent = line.copy()
    bent[21:, 1] = line[20, 1] - (np.arange(21, 41) - 20) * 3.0
    assert passes_through(bent, 20) is False
    line[22:] = np.nan
    assert passes_through(line, 21) is None


def test_dug_label_rules():
    ball = np.full((41, 2), 100.0)
    ball[25:, 1] = 100 - 5 * np.arange(16)  # rises after index 25
    assert dug_label("dug", False, "none", "good", True, 4, 4, ball, 25) == (True, "next_clip", True)
    assert dug_label("kill", True, "digL", "good", False, 4, 4, ball, 25) == (False, "next_clip", False)
    assert dug_label("unknown", True, "digL", "good", False, 4, 4, ball, 25) == (True, "image", False)
    assert dug_label("unknown", True, "blocker", "good", False, 4, 4, ball, 25)[0] is None
    assert dug_label("unknown", False, "none", "good", True, 4, 4, ball, 25) == (False, "image", False)
    assert dug_label("unknown", False, "none", "good", True, 10, 4, ball, 25)[0] is None  # out
    assert ball_rises_after(ball, 25) and not ball_rises_after(np.full((41, 2), 1.0), 25)


@pytest.mark.parametrize("outcome", ["blocked_or_covered", "attack_error_or_block"])
def test_dug_label_excluded_outcomes(outcome):
    ball = np.full((41, 2), 100.0)
    ball[25:, 1] = 100 - 5 * np.arange(16)
    # even with image evidence of a dig, the dig question does not apply
    assert dug_label(outcome, True, "digL", "good", False, 4, 4, ball, 25) == (None, "excluded", False)
    assert dug_from_outcome(outcome) == (None, "excluded")


def test_dug_label_terminal_unknown_uses_images():
    ball = np.full((41, 2), 100.0)
    ball[25:, 1] = 100 - 5 * np.arange(16)
    assert dug_label("terminal_unknown", True, "digR", "good", False, 4, 4, ball, 25) == (
        True, "image", False)
    assert dug_from_outcome("terminal_unknown") == (None, "none")
    assert dug_from_outcome("dug") == (True, "next_clip")
    assert dug_from_outcome("kill") == (False, "next_clip")


def test_block_deflects():
    from vbghost.features.arrival import block_deflects
    t = np.arange(41, dtype=float)
    straight = np.c_[100 + 10 * t, 100 + 6 * t]  # spike flying on through the block box
    assert block_deflects(straight, 20, 22) is False
    back = straight.copy()
    back[23:] = back[22] + np.c_[-8 * (t[23:] - 22), -3 * (t[23:] - 22)]  # turned back
    assert block_deflects(back, 20, 22) is True
    slow = straight.copy()
    slow[23:] = slow[22] + np.c_[2 * (t[23:] - 22), 1 * (t[23:] - 22)]
    assert block_deflects(slow, 20, 22) is True
    # pre-contact frames never count: a kink exactly at c is not a block deflection
    kink = straight.copy()
    kink[:20] = kink[20] + np.c_[-10 * (t[:20] - 20), 4 * (t[:20] - 20)]
    assert block_deflects(kink, 20, 21) is False
    assert block_deflects(np.full((41, 2), np.nan), 20, 22) is None


def test_block_deflects_needs_sustained_change():
    from vbghost.features.arrival import block_deflects
    t = np.arange(41, dtype=float)
    straight = np.c_[100 + 10 * t, 100 + 6 * t]
    # one jittered frame right after the hit is not a block touch
    jitter = straight.copy()
    jitter[23:] += np.array([-9.0, -5.0])
    assert block_deflects(jitter, 20, 22) is False
    # a one-frame annotation spike in the incoming velocity, then the ball flies on at
    # 70% speed (camera starting to pan): averaged incoming -> no "slowed at the block"
    spike = straight.copy()
    spike[22] += np.array([8.0, 4.0])
    spike[23:] = spike[22] + np.c_[7 * (t[23:] - 22), 4.2 * (t[23:] - 22)]
    assert block_deflects(spike, 20, 22) is False


def test_stabilize_ball_removes_camera_pan():
    from vbghost.features.arrival import stabilize_ball
    world_pt = np.array([5.0, 5.0])
    Hf = np.stack([np.array([[1, 0, -3.0 * j], [0, 1, 0], [0, 0, 1]]) for j in range(41)])
    # camera pans: image = world shifted by +3 px/frame -> ball pixel drifts
    ball = np.stack([world_pt + [3.0 * j, 0] for j in range(41)])
    stab = stabilize_ball(ball, Hf, 20)
    np.testing.assert_allclose(stab, np.tile(ball[20], (41, 1)))
    np.testing.assert_array_equal(stabilize_ball(ball, None, 20), ball)


def test_apex_reversal_is_not_an_arrival():
    clip = S.make_clip("left", "floor")
    b = clip.ball.copy()
    # a 2-px rise then fall right after the contact (lob apex / annotation noise)
    b[22, 1] = b[21, 1] - 2.0
    b[23, 1] = b[22, 1] + 1.0
    row, _ = build_sample(replace(clip, ball=b))
    assert row["arr_idx"] == 27 and row["arr_floor"]  # still the floor bounce
    assert row["arr_track_role"] != "attacker_side"
