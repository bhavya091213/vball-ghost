import numpy as np
import pytest

from vbghost.features.ball3d import crossing, fit_ballistic, simulate
from vbghost.geometry.camera import (
    Camera, backproject_to_height, camera_from_homography, clip_cameras,
    focal_from_homography, intrinsics, project, robust_focals,
)


def look_at(center, target, f=1500.0, w=1280, h=720) -> Camera:
    c = np.asarray(center, float)
    z = np.asarray(target, float) - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])  # image right
    x /= np.linalg.norm(x)
    y = np.cross(z, x)  # image down
    R = np.stack([x, y, z])
    return Camera(K=intrinsics(f, w / 2, h / 2), R=R, t=-R @ c)


def floor_h(cam: Camera) -> np.ndarray:
    G = cam.K @ np.column_stack([cam.R[:, 0], cam.R[:, 1], cam.t])
    H = np.linalg.inv(G)
    return H / H[2, 2]


SIDELINE = look_at([9.0, -14.0, 7.5], [10.0, 4.5, 1.0])


def test_focal_and_pose_recovered():
    H = floor_h(SIDELINE)
    f = focal_from_homography(H, 640, 360)
    assert f == pytest.approx(1500.0, rel=1e-4)
    cam = camera_from_homography(H * -3.7, 1500.0, 640, 360)  # scale/sign invariant
    assert np.allclose(cam.center, SIDELINE.center, atol=1e-6)
    assert np.allclose(cam.R, SIDELINE.R, atol=1e-6)
    pt = np.array([12.0, 3.0, 2.43])
    assert np.allclose(project(cam.P, pt), project(SIDELINE.P, pt), atol=1e-6)


def test_fronto_parallel_is_degenerate():
    top = look_at([9.0, 4.5, 20.0], [9.0, 4.5001, 0.0])
    assert np.isnan(focal_from_homography(floor_h(top), 640, 360))


def test_bad_homography_raises():
    with pytest.raises(ValueError):
        focal_from_homography(np.full((3, 3), np.nan), 640, 360)


def test_robust_focals_and_clip_cameras():
    f = np.array([1000.0, 1010, np.nan, 5000, 1020, 1030])
    ok = np.array([True, True, True, True, True, False])
    out = robust_focals(f, ok, window=5)
    assert np.all(out < 2000)
    H = np.repeat(floor_h(SIDELINE)[None], 5, axis=0)
    cams, raw = clip_cameras(H, np.ones(5, bool), 1280, 720)
    assert all(c is not None for c in cams)
    assert np.allclose(raw, 1500.0, rtol=1e-4)


def test_backproject_roundtrip():
    pt = np.array([11.0, 6.0, 0.4])
    uv = project(SIDELINE.P, pt)
    assert np.allclose(backproject_to_height(SIDELINE, uv, 0.4), pt, atol=1e-6)


def test_simulate_drag_free_matches_rk4_limit():
    p0, v0 = np.array([8.0, 4.0, 3.0]), np.array([15.0, 2.0, -5.0])
    ts = np.linspace(0, 0.4, 9)
    a = simulate(p0, v0, ts, k=0.0)
    b = simulate(p0, v0, ts, k=0.0, exact=True)
    assert np.allclose(a, b, atol=1e-6)


def test_closed_form_drag_close_to_rk4_for_spikes():
    p0, v0 = np.array([8.0, 4.0, 3.0]), np.array([22.0, 3.0, -6.0])
    ts = np.linspace(0, 0.5, 11)
    a = simulate(p0, v0, ts, k=0.035)
    b = simulate(p0, v0, ts, k=0.035, exact=True)
    assert np.max(np.linalg.norm(a - b, axis=1)) < 0.05
    with pytest.raises(ValueError):
        simulate(p0, v0, np.array([0.2, 0.1]))


def test_drag_shortens_flight():
    p0, v0 = np.array([8.0, 4.0, 3.0]), np.array([20.0, 0.0, -3.0])
    land_free, _ = crossing(p0, v0, 0.0, k=0.0)
    land_drag, _ = crossing(p0, v0, 0.0, k=0.035)
    assert land_drag[0] < land_free[0]
    # analytic drag-free landing
    t = (-3.0 + np.sqrt(9.0 + 2 * 9.81 * 3.0)) / 9.81
    assert land_free[0] == pytest.approx(8.0 + 20.0 * t, abs=0.02)


def test_fit_recovers_noise_free_landing():
    p0, v0 = np.array([8.2, 3.5, 3.1]), np.array([18.0, 3.0, -6.0])
    fps = 25.0
    frames = np.arange(0, 7)
    pos = simulate(p0, v0, frames / fps)
    uv = project(SIDELINE.P, pos)
    res = fit_ballistic([SIDELINE] * 7, uv, frames, fps, "left", prior_xy=p0[:2])
    true_land, _ = crossing(p0, v0, 0.4)
    assert res.rmse_px < 0.5
    assert np.linalg.norm(res.land_dig - true_land) < 0.3


def test_fit_input_errors():
    with pytest.raises(ValueError):
        fit_ballistic([SIDELINE] * 2, np.zeros((2, 2)), np.arange(2), 25, "left")
    with pytest.raises(ValueError):
        fit_ballistic([SIDELINE] * 3, np.zeros((3, 2)), np.arange(3), 25, "middle")


def test_consistency_zero_for_true_camera():
    from vbghost.geometry.camera import consistency
    H = floor_h(SIDELINE)
    assert consistency(H, 1500.0, 640, 360) < 1e-9
    assert consistency(H, 3000.0, 640, 360) > 1e-3
