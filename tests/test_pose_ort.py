import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vbghost.cv.pose_ort import boxes_to_center_scale, decode_simcc, warp_matrix  # noqa: E402

WH = (192, 256)


def test_center_scale_aspect_and_padding():
    c, s = boxes_to_center_scale(np.array([[100, 200, 140, 300]]), WH)
    assert np.allclose(c, [[120, 250]])
    assert np.isclose(s[0, 0] / s[0, 1], WH[0] / WH[1])
    assert np.isclose(s[0, 1], 100 * 1.25)  # tall box: height padded
    c, s = boxes_to_center_scale(np.array([[0, 0, 200, 50]]), WH)  # wide box
    assert np.isclose(s[0, 0], 250) and np.isclose(s[0, 1], 250 / (WH[0] / WH[1]))


def test_roundtrip_point_through_crop_and_decode():
    box = np.array([[310.0, 120.0, 370.0, 260.0]])
    c, s = boxes_to_center_scale(box, WH)
    m = warp_matrix(c[0], s[0], WH)
    pts = np.array([[330.5, 150.2], [355.0, 255.0], [312.0, 121.0]])
    in_px = pts @ m[:, :2].T + m[:, 2]  # image -> model input
    assert (in_px >= 0).all() and (in_px[:, 0] < WH[0]).all() and (in_px[:, 1] < WH[1]).all()
    # synthetic SimCC logits with a peak at the (2x upsampled) model-input coordinate
    k = len(pts)
    sx = np.zeros((1, k, WH[0] * 2), np.float32)
    sy = np.zeros((1, k, WH[1] * 2), np.float32)
    for j, (px, py) in enumerate(in_px):
        sx[0, j, int(round(px * 2))] = 5.0
        sy[0, j, int(round(py * 2))] = 3.0
    out = decode_simcc(sx, sy, c, s, WH)
    err = np.abs(out[0, :, :2] - pts).max()
    assert err < 1.0, err
    assert np.allclose(out[0, :, 2], 3.0)  # conf = min(peak_x, peak_y)
