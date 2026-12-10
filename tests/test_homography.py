import numpy as np
import pytest

from vbghost.geometry import homography as hg


def _camera_h() -> np.ndarray:
    """A plausible image->world homography for a 1280x720 sideline view."""
    world = np.array([(0, 0), (18, 0), (18, 9), (0, 9)], float)
    img = np.array([(100, 650), (1180, 650), (980, 330), (300, 330)], float)
    H, _ = hg.fit_from_points(img, world)
    return H


def test_apply_h_roundtrip() -> None:
    H = _camera_h()
    pts = np.array([[9.0, 4.5], [3.0, 1.0], [17.0, 8.0]])
    img = hg.apply_h(np.linalg.inv(H), pts)
    np.testing.assert_allclose(hg.apply_h(H, img), pts, atol=1e-9)


def test_apply_h_does_not_mutate() -> None:
    H = _camera_h()
    pts = np.array([[1.0, 2.0]])
    H0, p0 = H.copy(), pts.copy()
    hg.apply_h(H, pts)
    np.testing.assert_array_equal(H, H0)
    np.testing.assert_array_equal(pts, p0)


def test_fit_from_points_ransac_rejects_outlier() -> None:
    H = _camera_h()
    world = hg.COURT_POINTS.copy()
    img = hg.apply_h(np.linalg.inv(H), world)
    img_bad = img.copy()
    img_bad[3] += (80, -40)
    H2, inl = hg.fit_from_points(img_bad, world, thresh_m=0.3)
    assert not inl[3] and inl.sum() == len(world) - 1
    assert hg.corner_error_m(H2, H) < 1e-6


def test_plausibility_flags_mirrors() -> None:
    H = _camera_h()
    assert hg.is_plausible(H, 1280, 720)
    flip_y = np.array([[1, 0, 0], [0, -1, 9], [0, 0, 1]], float)  # near<->far
    flip_x = np.array([[-1, 0, 18], [0, 1, 0], [0, 0, 1]], float)  # left<->right
    assert not hg.is_plausible(flip_y @ H, 1280, 720)
    assert not hg.is_plausible(flip_x @ H, 1280, 720)
    assert not hg.is_plausible(np.full((3, 3), np.nan), 1280, 720)


def test_chain_homographies_recovers_pan() -> None:
    H0 = _camera_h()
    shift = np.array([[1, 0, 5.0], [0, 1, -2.0], [0, 0, 1]])  # frame i -> i+1 pixels
    pair = [shift] * 4
    Hs = hg.chain_homographies(H0, 2, pair)
    p_w = np.array([[9.0, 4.5]])
    p0 = hg.apply_h(np.linalg.inv(H0), p_w)
    for i, H in enumerate(Hs):
        expect = p0 + (i - 2) * np.array([5.0, -2.0])
        np.testing.assert_allclose(hg.apply_h(np.linalg.inv(H), p_w), expect, atol=1e-6)


def test_chain_breaks_on_missing_pair() -> None:
    Hs = hg.chain_homographies(_camera_h(), 0, [np.eye(3), None, np.eye(3)])
    assert Hs[1] is not None and Hs[2] is None and Hs[3] is None


def test_smooth_homographies_interpolates_gap() -> None:
    H = _camera_h()
    Hs = np.stack([H] * 5)
    ok = np.array([True, True, False, True, True])
    S = hg.smooth_homographies(Hs, ok, sigma=1.0)
    assert np.all(np.isfinite(S))
    assert hg.corner_error_m(S[2], H) < 1e-6


def test_smooth_all_missing_is_nan() -> None:
    S = hg.smooth_homographies(np.stack([np.eye(3)] * 3), np.zeros(3, bool))
    assert np.all(np.isnan(S))


def test_line_score_on_synthetic_render() -> None:
    cv2 = pytest.importorskip("cv2")
    H = _camera_h()
    img = np.full((720, 1280, 3), (60, 120, 200), np.uint8)
    Hi = np.linalg.inv(H)
    for a, b in hg.COURT_LINES.values():
        p = hg.apply_h(Hi, np.array([a, b])).astype(int)
        cv2.line(img, tuple(p[0]), tuple(p[1]), (255, 255, 255), 3)
    ev = hg.LineEvidence.from_image(img)
    assert hg.line_score(H, ev) > 0.9
    shifted = np.array([[1, 0, 1.0], [0, 1, 0.7], [0, 0, 1]]) @ H
    assert hg.line_score(shifted, ev) < 0.5
    refined = hg.refine_to_lines(np.array([[1, 0, 0.15], [0, 1, 0.1], [0, 0, 1]]) @ H, ev)
    assert hg.corner_error_m(refined, H) < 0.1
