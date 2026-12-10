"""Pure maths of the 3-D replay: projection, look-at, easing, painter order, billboards,
constrained ball arc and camera blending."""
import numpy as np
import pytest

from vbghost.geometry.camera import Camera, intrinsics
from vbghost.viz3d.billboards import corners_world, lift_points, plane_basis
from vbghost.viz3d.camera_path import (PATHS, BroadcastTrack, SceneInfo, ease, gauss_smooth,
                                       make_shot)
from vbghost.viz3d.render import painter_order
from vbghost.viz3d.scene import ballistic_through
from vbghost.viz3d.vcam import (VCam, blend_cams, clip_segment, look_at, look_at_rotation,
                                rotation_exp, rotation_log)

SIZE = (1920, 1080)


def test_look_at_rotation_is_proper_and_points_at_target():
    R = look_at_rotation(np.array([0.0, -10, 5]), np.array([9.0, 4.5, 0]))
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0)
    fwd = np.array([9.0, 14.5, -5]) / np.linalg.norm([9.0, 14.5, -5])
    assert np.allclose(R[2], fwd)
    assert R[1][2] < 0  # image "down" points down in the world


def test_look_at_rejects_vertical_with_z_up():
    with pytest.raises(ValueError):
        look_at_rotation(np.array([9.0, 4.5, 20]), np.array([9.0, 4.5, 0]))


def test_projection_centre_and_axes():
    cam = look_at((9.0, -10.0, 0.0), (9.0, 0.0, 0.0), 1000.0, SIZE)
    assert np.allclose(cam.project(np.array([9.0, 5.0, 0.0])), [960, 540])
    right, up = cam.project(np.array([10.0, 0.0, 0.0])), cam.project(np.array([9.0, 0.0, 1.0]))
    assert right[0] > 960 and np.isclose(right[0], 960 + 100)  # +X to the right at 10 m
    assert up[1] < 540  # +Z is up in the image
    assert np.isnan(cam.project(np.array([9.0, -20.0, 0.0]))).all()  # behind the camera


def test_floor_homography_matches_projection():
    cam = look_at((2.0, -8.0, 9.0), (10.0, 4.0, 0.0), 1300.0, SIZE)
    pts = np.array([[0.0, 0.0], [18.0, 9.0], [9.0, 4.5], [3.0, 7.0]])
    h = np.c_[pts, np.ones(4)] @ cam.floor_homography().T
    assert np.allclose(h[:, :2] / h[:, 2:], cam.project(np.c_[pts, np.zeros(4)]), atol=1e-6)


def test_horizon_mask_bottom_floor_top_sky():
    cam = look_at((9.0, -10.0, 2.0), (9.0, 4.5, 1.5), 900.0, (320, 180))
    m = cam.horizon_mask()
    assert m[-1].all() and not m[0].any()


def test_clip_segment_near_plane():
    cam = look_at((0.0, 0.0, 0.0), (0.0, 10.0, 0.0), 1000.0, SIZE)
    a, b = clip_segment(cam, np.array([0.0, -5, 0]), np.array([0.0, 5, 0]))
    assert cam.depth(a) >= 0.3 - 1e-6 and np.allclose(b, [0, 5, 0])
    assert clip_segment(cam, np.array([0.0, -5, 0]), np.array([1.0, -1, 0])) is None


def test_ease_endpoints_and_monotone():
    x = np.linspace(-0.5, 1.5, 101)
    e = ease(x)
    assert e[0] == 0 and e[-1] == 1 and np.isclose(ease(0.5), 0.5)
    assert (np.diff(e) >= -1e-12).all()
    d = 1e-4  # zero slope at the ends
    assert ease(d) / d < 1e-3 and (1 - ease(1 - d)) / d < 1e-3


def test_rotation_log_exp_roundtrip_and_blend_endpoints():
    w = np.array([0.3, -0.5, 1.1])
    assert np.allclose(rotation_log(rotation_exp(w)), w)
    a = look_at((0, -10, 5), (9, 4.5, 0), 900.0, SIZE)
    b = look_at((20, 4, 8), (9, 4.5, 0), 1500.0, SIZE)
    for s, ref in ((0.0, a), (1.0, b)):
        m = blend_cams(a, b, s)
        assert np.allclose(m.R, ref.R) and np.allclose(m.eye, ref.eye) and np.isclose(m.f, ref.f)
    mid = blend_cams(a, b, 0.5)
    assert np.allclose(mid.R @ mid.R.T, np.eye(3), atol=1e-9)


def test_painter_order_net_split():
    depths = np.array([10.0, 20.0, 5.0, 15.0])
    sides = np.array([-1.0, 1.0, -1.0, 1.0])  # camera on the X < 9 side
    assert painter_order(depths, sides, cam_side=-3.0) == [1, 3, -1, 0, 2]
    assert painter_order(depths, sides, cam_side=4.0) == [0, 2, -1, 1, 3]
    assert painter_order(depths, sides, cam_side=0.0) == [-1, 1, 3, 0, 2]


def test_billboard_faces_eye_and_lifts_exactly():
    p0 = np.array([12.0, 3.0, 0.0])
    eye = np.array([5.0, -12.0, 9.0])
    n, r = plane_basis(p0, eye)
    assert np.isclose(n @ r, 0) and np.isclose(n[2], 0) and np.isclose(np.linalg.norm(r), 1)
    c = corners_world(p0[:2], np.array([-0.4, 0.4, 1.9]), eye)
    assert np.allclose(c[2:, 2], 0) and np.allclose(c[:2, 2], 1.9)
    assert np.allclose((c - p0) @ n, 0)  # all corners on the plane
    R = look_at_rotation(eye, np.array([9.0, 4.5, 0.0]))
    cam = Camera(K=intrinsics(1200.0, 640, 360), R=R, t=-R @ eye)
    vc = VCam(eye, R, 1200.0, (1280, 720))
    loc = np.array([[0.3, 1.2], [-0.2, 0.1]])
    world = p0 + loc[:, :1] * r + loc[:, 1:] * np.array([0, 0, 1.0])
    assert np.allclose(lift_points(cam, vc.project(world), p0, n, r), loc, atol=1e-6)


def test_ballistic_through_hits_both_ends():
    p0, p1 = np.array([8.0, 4.0, 3.0]), np.array([15.0, 6.0, 0.11])
    pts = ballistic_through(p0, p1, 0.8, np.array([0.0, 0.4, 0.8]))
    assert np.allclose(pts[0], p0) and np.allclose(pts[-1], p1)
    with pytest.raises(ValueError):
        ballistic_through(p0, p1, 0.0, np.array([0.0]))


def test_gauss_smooth_fills_invalid_rows():
    x = np.array([[0.0], [np.nan], [2.0], [np.nan]])
    out = gauss_smooth(np.nan_to_num(x), np.isfinite(x[:, 0]), 1.0)
    assert np.isfinite(out).all() and 0 < out[1, 0] < 2


def _info() -> SceneInfo:
    cam = look_at((9.0, -14.0, 7.0), (9.0, 4.5, 0.0), 1400.0, (1280, 720))
    from vbghost.geometry.camera import Camera as C
    c = C(K=cam.K, R=cam.R, t=cam.t)
    bt = BroadcastTrack.from_cameras([c] * 41, (1280, 720))
    return SceneInfo(t0=10, t1=29, c=20, sgn=1.0, attacker=np.array([7.0, 4.0]), broadcast=bt)


@pytest.mark.parametrize("name", PATHS)
def test_shots_are_smooth_and_start_at_broadcast(name):
    si = _info()
    shot = make_shot(name, si, SIZE)
    assert len(shot.cams) == len(shot.taus) == len(shot.ghost_alpha)
    eyes = np.array([c.eye for c in shot.cams])
    assert np.abs(np.diff(eyes, axis=0)).max() < 0.6  # no camera jumps between frames
    assert (np.diff(shot.taus) >= 0).all()
    if name == "broadcast_to_high":
        b = si.broadcast.at(shot.taus[0], SIZE)
        assert np.allclose(shot.cams[0].R, b.R) and np.allclose(shot.cams[0].eye, b.eye)
