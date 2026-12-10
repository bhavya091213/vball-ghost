import numpy as np
import pytest

from synth_scene import BOX_H, H_IW, H_WI, box_from_feet
from vbghost.features import positions as P
from vbghost.geometry.court import apply_h


def test_fill_homographies_nearest_ok():
    H = np.repeat(np.eye(3)[None], 41, axis=0) * np.arange(1, 42)[:, None, None]
    ok = np.zeros(41, bool)
    ok[[5, 30]] = True
    Hf, src = P.fill_homographies(H, ok)
    assert src[0] == 5 and src[17] == 5 and src[18] == 30 and src[40] == 30
    np.testing.assert_array_equal(Hf[0], H[5])
    _, src_none = P.fill_homographies(H, np.zeros(41, bool))
    assert (src_none == -1).all()


def test_world_tracks_recover_static_player():
    feet = apply_h(H_WI, np.array([13.0, 2.0]))
    boxes = np.full((1, 41, 4), np.nan)
    boxes[0, 10:30] = box_from_feet(feet)
    raw, sm = P.world_tracks(boxes, np.repeat(H_IW[None], 41, axis=0))
    np.testing.assert_allclose(raw[0, 10:30], [[13.0, 2.0]] * 20, atol=1e-9)
    np.testing.assert_allclose(sm[0, 10:30], [[13.0, 2.0]] * 20, atol=1e-9)
    assert np.isnan(raw[0, :10]).all() and np.isnan(sm[0, 30:]).all()


def test_smoothing_is_nan_aware_and_linear_preserving():
    x = np.full((1, 41, 2), np.nan)
    x[0, 10:30, 0] = np.arange(20.0)
    x[0, 10:30, 1] = 1.0
    sm = P.smooth_tracks(x)
    np.testing.assert_allclose(sm[0, 11:29, 0], np.arange(1.0, 19.0))
    assert sm[0, 10, 0] == pytest.approx(1 / 3)  # edge: (2*0 + 1*1) / 3
    assert np.isnan(sm[0, 9]).all()


def _jumping_box(lift_frames, lift=30.0):
    feet = np.array([500.0, 500.0])
    b = np.full((41, 4), np.nan)
    for i in range(10, 30):
        b[i] = box_from_feet(feet, lift if i in lift_frames else 0.0)
    return b


def test_takeoff_and_ground_index():
    b = _jumping_box(range(18, 24))
    assert P.takeoff_index(b, 12, 19) == 17  # latest of the equal floor frames
    assert P.ground_index(b, 20) == 17  # airborne at 20 -> last floor frame
    assert P.ground_index(b, 15) == 15
    small = _jumping_box(range(18, 24), lift=0.1 * BOX_H)  # below the 15% threshold
    assert P.ground_index(small, 20) == 20
    assert P.ground_index(b, 35) == 29  # clamped to the last tracked frame
    assert P.ground_index(np.full((41, 4), np.nan), 20) is None


def test_slope():
    s = np.stack([np.arange(41.0) * 0.2, np.full(41, 3.0)], axis=1)
    np.testing.assert_allclose(P.slope(s, 5, 9), [0.2, 0.0])
    assert np.isnan(P.slope(s, 40, 45)).all()
