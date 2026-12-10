import numpy as np
import pytest

from vbghost.geometry import court as c


def test_constants():
    assert (c.COURT_LENGTH, c.COURT_WIDTH, c.NET_X) == (18.0, 9.0, 9.0)
    assert c.ATTACK_LINE_X == (6.0, 12.0)
    assert (c.NET_HEIGHT_MEN, c.NET_HEIGHT_WOMEN) == (2.43, 2.24)


def test_apply_h():
    H = np.array([[2.0, 0, 1], [0, 3.0, -1], [0, 0, 1]])
    out = c.apply_h(H, np.array([[1.0, 1.0], [np.nan, 0.0]]))
    np.testing.assert_allclose(out[0], [3, 2])
    assert np.isnan(out[1]).all()
    P = np.array([[1.0, 0, 0], [0, 1, 0], [0.5, 0, 1]])
    np.testing.assert_allclose(c.apply_h(P, np.array([2.0, 4.0])), [1.0, 2.0])
    np.testing.assert_allclose(c.apply_h(np.linalg.inv(P), c.apply_h(P, [[2.0, 4.0]])), [[2, 4]])
    with pytest.raises(ValueError):
        c.apply_h(np.eye(2), [[1, 2]])


@pytest.mark.parametrize("side", ["left", "right"])
def test_canonical_roundtrip_and_proper(side):
    rng = np.random.default_rng(0)
    xy = rng.uniform([0, 0], [18, 9], size=(50, 2))
    np.testing.assert_allclose(c.canonical_to_world(c.world_to_canonical(xy, side), side), xy)
    A = c.canonical_affine(side)
    assert np.linalg.det(A[:2, :2]) == pytest.approx(1.0)
    homog = np.c_[xy, np.ones(len(xy))]
    np.testing.assert_allclose((homog @ A.T)[:, :2], c.world_to_canonical(xy, side))


def test_canonical_semantics():
    # attack from left: defenders on right half; net -> d=0, end line -> d=9
    np.testing.assert_allclose(c.world_to_canonical([[9, 0], [18, 9]], "left"), [[0, 0], [9, 9]])
    # attack from right: defenders on left half; their left sideline is the far one (Y=9)
    np.testing.assert_allclose(c.world_to_canonical([[9, 9], [0, 0]], "right"), [[0, 0], [9, 9]])


@pytest.mark.parametrize("side", ["left", "right"])
def test_left_stays_left(side):
    """Facing the net, the cross product (facing x left-hand) matches in both frames."""
    facing_world = np.array([-1.0, 0]) if side == "left" else np.array([1.0, 0])
    left_world = np.array([-facing_world[1], facing_world[0]])  # rotate CCW 90 deg
    A = c.canonical_affine(side)[:2, :2]
    facing_can, left_can = A @ facing_world, A @ left_world
    np.testing.assert_allclose(facing_can, [-1, 0])  # face toward d=0 (the net)
    np.testing.assert_allclose(left_can, [0, -1])  # left = decreasing w, so w=0 is left


def test_in_court_and_half():
    pts = np.array([[0, 0], [18.4, 9], [-1, 4], [5, 4], [12, 4], [np.nan, 1]])
    assert list(c.in_court(pts)) == [True, False, False, True, True, False]
    assert list(c.in_court(pts, margin=0.5)) == [True, True, False, True, True, False]
    assert list(c.in_half(pts, "left")) == [True, False, False, True, False, False]
    assert list(c.in_half(pts, "right", margin=0.5)) == [False, True, False, False, True, False]
    assert list(c.side_of(np.array([[3, 1], [9, 1], [np.nan, 1]]))) == ["left", "right", ""]


def test_sides():
    assert c.attack_side_from_activity("l-spike") == "left"
    assert c.attack_side_from_activity("r_spike") == "right"
    assert c.other_side("left") == "right"
    with pytest.raises(ValueError):
        c.check_side("up")
    with pytest.raises(ValueError):
        c.attack_side_from_activity("spike")
