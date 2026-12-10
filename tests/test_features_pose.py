import numpy as np
import pytest

from vbghost.features import pose_features as pf


def _kp(conf=0.9):
    """Upright player facing +x: right arm raised overhead and bent at 90 deg."""
    k = np.zeros((17, 3))
    k[:, 2] = conf
    k[pf.L_SH, :2], k[pf.R_SH, :2] = (100, 100), (120, 100)
    k[pf.L_HIP, :2], k[pf.R_HIP, :2] = (100, 150), (120, 150)
    k[pf.L_EL, :2], k[pf.L_WR, :2] = (100, 125), (100, 145)  # left arm hanging
    k[pf.R_EL, :2], k[pf.R_WR, :2] = (120, 70), (140, 70)  # right: up, forearm to +x
    k[pf.L_KN, :2], k[pf.R_KN, :2] = (100, 175), (120, 175)
    k[pf.L_AN, :2], k[pf.R_AN, :2] = (100, 200), (140, 200)
    return k


def test_attacker_angles_left_and_mirrored():
    a = pf.attacker_pose(_kp(), "left")
    assert a["shoulder_ang"] == pytest.approx(0.0)
    assert a["hip_ang"] == pytest.approx(0.0) and a["sh_hip_twist"] == pytest.approx(0.0)
    assert a["arm_side"] == "R"
    assert a["arm_elbow_ang"] == pytest.approx(90.0)
    assert a["arm_abduction"] == pytest.approx(180.0)  # upper arm straight up
    assert a["torso_lean"] == pytest.approx(0.0)
    assert a["arm_dir_n"] == pytest.approx(np.degrees(np.arctan2(20, 30)))
    r = pf.attacker_pose(_kp(), "right")
    assert r["shoulder_ang"] == pytest.approx(0.0)
    assert r["shoulder_ang_n"] == pytest.approx(180.0)
    assert r["arm_dir_n"] == pytest.approx(-a["arm_dir_n"])
    assert r["arm_elbow_ang"] == pytest.approx(a["arm_elbow_ang"])


def test_torso_lean_sign_follows_direction():
    k = _kp()
    k[[pf.L_SH, pf.R_SH], 0] += 50  # shoulders 50 px further along +x than hips
    expected = np.degrees(np.arctan2(50, 50))
    assert pf.attacker_pose(k, "left")["torso_lean_n"] == pytest.approx(expected)
    assert pf.attacker_pose(k, "right")["torso_lean_n"] == pytest.approx(-expected)
    assert pf.attacker_pose(k, "right")["torso_lean"] == pytest.approx(expected)


def test_digger_descriptors():
    d = pf.digger_pose(_kp())
    assert d["crouch"] == pytest.approx(0.5)  # hips halfway between shoulders and ankles
    assert d["knee_ang"] == pytest.approx((180.0 + np.degrees(np.pi - np.arctan2(20, 25))) / 2,
                                          rel=1e-6)
    assert d["stance_w"] == pytest.approx(40 / 50)
    assert d["wrist_rel_hip"] == pytest.approx(((145 + 70) / 2 - 150) / 50)
    assert d["hands_apart"] == pytest.approx(np.hypot(40, 75) / 20)
    assert d["pose_conf"] == pytest.approx(0.9)


def test_low_confidence_gives_nan_and_no_mutation():
    k = _kp()
    k[pf.R_EL, 2] = 0.1
    before = k.copy()
    a = pf.attacker_pose(k, "left")
    assert np.isnan(a["arm_elbow_ang"]) and np.isnan(a["arm_abduction"])
    assert a["shoulder_ang"] == pytest.approx(0.0)
    np.testing.assert_array_equal(k, before)
    assert np.isnan(pf.digger_pose(_kp(conf=0.2))["crouch"])


def test_hands_apart_floor_for_side_on_player():
    k = _kp()
    k[pf.R_SH, :2] = (101, 100)  # side-on: shoulders overlap in the image
    sw = pf.SHOULDER_FLOOR * pf.torso_length(k)
    assert pf.digger_pose(k)["hands_apart"] == pytest.approx(
        np.linalg.norm(k[pf.L_WR, :2] - k[pf.R_WR, :2]) / sw)


def test_bad_shape_and_side():
    with pytest.raises(ValueError):
        pf.attacker_pose(np.zeros((16, 3)), "left")
    with pytest.raises(ValueError):
        pf.direction_normalise(_kp(), "up")
