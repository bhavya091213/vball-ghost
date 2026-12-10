"""Pure helpers of the ghost-digger video."""
from __future__ import annotations

import numpy as np
import pytest

from vbghost.viz.video_export import letterbox, split_frame
from vbghost.viz.video_geom import (dashed_segments, ease, floor_ellipse, ghost_track,
                                    local_scale, offset_scale, smooth_track)
from vbghost.viz.video_seg import CANON, blend_mask, place_mask, stabilise


def test_ease_endpoints_monotone_and_clipped():
    x = np.linspace(-0.5, 1.5, 41)
    y = ease(x)
    assert y[0] == 0 and y[-1] == 1
    assert np.all(np.diff(y) >= 0)
    assert ease(0.5) == pytest.approx(0.5)


def test_offset_scale_ramps_then_holds():
    s = offset_scale(np.arange(41), 10, 20)
    assert np.all(s[:11] == 0)
    assert np.all(s[20:] == 1)
    assert 0 < s[15] < 1
    assert np.all(offset_scale(np.arange(5), 10, 8) == 1)  # contact before ramp start


def test_ghost_track_interpolates_and_holds_after_contact():
    T, c = 41, 20
    actual = np.full((T, 2), np.nan)
    actual[10:30] = np.column_stack([np.arange(20) * 0.1, np.zeros(20)])
    g = ghost_track(actual, np.array([1.0, -2.0]), 10, c)
    assert np.allclose(g[10], actual[10])  # no offset at ramp start
    assert np.allclose(g[c], actual[c] + [1.0, -2.0])
    assert np.allclose(g[c + 1:], g[c])  # held, also where actual is NaN
    assert np.isnan(g[:10]).all()


def test_ghost_track_rejects_bad_input():
    with pytest.raises(ValueError):
        ghost_track(np.zeros((41, 3)), np.zeros(2), 10, 20)
    with pytest.raises(ValueError):
        ghost_track(np.zeros((41, 2)), np.zeros(2), 10, 41)


def test_smooth_track_keeps_nan_and_constant():
    p = np.ones((6, 2))
    p[2] = np.nan
    out = smooth_track(p, 1.0)
    assert np.isnan(out[2]).all()
    assert np.allclose(out[[0, 1, 3, 4, 5]], 1)


def test_floor_ellipse_identity_and_perspective():
    ring = floor_ellipse(np.eye(3), np.array([2.0, 3.0]), 0.4, n=24)
    assert ring.shape == (24, 2)
    assert np.allclose(np.hypot(*(ring - [2, 3]).T), 0.4)
    S = np.diag([50.0, 20.0, 1.0])  # anisotropic scale -> ellipse 20 x 8 px semi-axes
    e = floor_ellipse(S, np.zeros(2), 0.4)
    assert np.ptp(e[:, 0]) == pytest.approx(40, rel=1e-3)
    assert np.ptp(e[:, 1]) == pytest.approx(16, rel=1e-2)
    P = np.array([[1, 0, 0], [0, 1, 0], [0, 0.2, 1.0]])  # projective: far side smaller
    far, near = local_scale(P, np.array([0, 5.0])), local_scale(P, np.array([0, 0.0]))
    assert far < near
    with pytest.raises(ValueError):
        floor_ellipse(np.eye(3), np.zeros(2), 0.0)


def test_floor_ellipse_axis_aligned_semi_axes():
    e = floor_ellipse(np.eye(3), np.array([1.0, 2.0]), (3.0, 0.5), n=72)
    assert np.ptp(e[:, 0]) == pytest.approx(6.0, rel=1e-3)
    assert np.ptp(e[:, 1]) == pytest.approx(1.0, rel=1e-2)
    assert np.allclose(e.mean(0), [1.0, 2.0], atol=1e-9)
    assert np.allclose(floor_ellipse(np.eye(3), np.zeros(2), (0.4, 0.4)),
                       floor_ellipse(np.eye(3), np.zeros(2), 0.4))
    with pytest.raises(ValueError):
        floor_ellipse(np.eye(3), np.zeros(2), (1.0, 0.0))


def test_load_arc_quality_gate_and_sigma_clamp():
    pd = pytest.importorskip("pandas")
    from vbghost.viz.video_scene import load_arc
    assert load_arc(pd.Series({"quality": "none", "contact_X": 1.0})) is None
    assert load_arc(None) is None
    pytest.importorskip("vbghost.features.ball3d")
    row = pd.Series({"quality": "approx", "fps": 25.0, "contact_X": 9.0, "contact_Y": 4.5,
                     "contact_Z": 3.0, "v0_X": 8.0, "v0_Y": 0.0, "v0_Z": 0.0,
                     "land0_X": 15.0, "land0_Y": 4.5, "sigma_d": 0.1, "sigma_w": float("nan")})
    arc = load_arc(row)
    assert arc is not None and arc.sigma == (0.5, 4.0)


def test_local_scale_uniform():
    assert local_scale(np.diag([30.0, 30.0, 1.0]), np.array([1.0, 2.0])) == pytest.approx(30)


def test_dashed_segments_lengths_and_nan_break():
    segs = dashed_segments(np.array([[0, 0], [100, 0.0]]), dash=10, gap=5)
    assert len(segs) == 7
    assert all(np.ptp(s[:, 0]) <= 10 + 1e-6 for s in segs)
    broken = dashed_segments(np.array([[0, 0], [30, 0], [np.nan, np.nan], [40, 0], [70, 0.0]]),
                             dash=100, gap=5)
    assert len(broken) == 2


def test_stabilise_fills_failures_and_averages():
    a = np.ones(CANON[::-1], np.float32)
    out = stabilise([None, a, None, a * 0], radius=0)
    assert np.allclose(out[0], 1) and np.allclose(out[2], 1) and np.allclose(out[3], 0)
    assert stabilise([None, None]) == [None, None]
    sm = stabilise([a, a * 0, a], radius=1)
    assert np.allclose(sm[1], 2 / 3)


def test_place_and_blend_mask_clip_to_frame():
    m = place_mask(np.ones(CANON[::-1], np.float32), 10, 20)
    assert m.shape == (20, 10) and m.all()
    img = np.zeros((30, 30, 3), np.uint8)
    out = blend_mask(img, m, (25, 20), (0, 0, 200), 0.5, None)
    assert out[25, 27, 2] == 100 and out[5, 5, 2] == 0
    assert img.sum() == 0  # input untouched
    assert np.array_equal(blend_mask(img, m, (100, 100), (0, 0, 200), 0.5, None), img)


def test_letterbox_and_split_sizes():
    img = np.full((720, 1280, 3), 100, np.uint8)
    lb = letterbox(img, (960, 960))
    assert lb.shape == (960, 960, 3) and lb[0, 0].sum() == 0 and lb[480, 480, 0] == 100
    sp = split_frame(img, img, np.zeros((80, 1280, 3), np.uint8))
    assert sp.shape == (1080, 1920, 3)
    sp = split_frame(img, img, np.zeros((80, 1920, 3), np.uint8), cx=5000.0)
    assert sp.shape == (1080, 1920, 3) and sp[500, 100, 0] == 100  # halves filled, no bars


def test_crop_to_clamps_and_centres():
    from vbghost.viz.video_export import crop_to
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:, :640] = 200
    left = crop_to(img, (960, 1000), cx=-50.0)  # clamped to the left edge: mostly bright
    right = crop_to(img, (960, 1000), cx=1e9)
    assert left.shape == (1000, 960, 3) and left[:, :800].mean() > 190 and right[:, 100:].mean() < 5


def test_blend_mask_outline_outside_and_inner_edge():
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    img = np.full((20, 20, 3), 100, np.uint8)
    out = blend_mask(img, m, (0, 0), (0, 0, 0), 0.0, (255, 255, 255), 2, inner_edge=(0, 0, 0))
    assert out[10, 3, 0] > 150  # light ring just outside
    assert out[10, 5, 0] < 60  # dark 1 px inner edge
    assert out[10, 10, 0] == 100  # interior untouched at alpha 0
