"""Leakage and mirroring tests for the causal read features."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vbghost.read.features import BALL, OFFSETS, clip_features
from vbghost.read.kinematics import ClipSeries, match_attacker, stabilise_upto

C = 20
W_IMG = 1280.0


def _scene(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = np.array([600.0, 300.0]) + rng.normal(0, 30, (17, 2))
    t = np.arange(41)[:, None, None]
    kp = base[None] + rng.normal(0, 3, (41, 17, 2)) + t * np.array([2.0, -1.0])
    ball = np.stack([400 + 15 * np.arange(41), 200 + (np.arange(41) - 15) ** 2 * 0.8], 1)
    H = np.repeat(np.eye(3)[None], 41, 0) + rng.normal(0, 1e-5, (41, 3, 3))
    dig = rng.normal(0, 1, (3, 20, 2)) + np.array([6.0, 4.5])
    return kp, ball, H, dig


def _ctx() -> pd.Series:
    return pd.Series(dict(att_w=1.5, att_d=-2.0, att_vd=0.05, att_vw=0.01, n_block=2,
                          block_rel_w=0.8, block_span=1.2))


def _feats(kp, ball, H, dig, k, mirror=1.0) -> dict:
    return clip_features(ClipSeries(kp=kp, ball=ball, H=H, dig=dig, c=C, mirror=mirror), _ctx(), k)


def _same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for key in a:
        assert np.isclose(a[key], b[key], equal_nan=True, atol=1e-8), key


@pytest.mark.parametrize("k", OFFSETS)
def test_no_future_frames_used(k):
    kp, ball, H, dig = _scene()
    ref = _feats(kp, ball, H, dig, k)
    rng = np.random.default_rng(99)
    now = C + k
    kp2, ball2, H2, dig2 = kp.copy(), ball.copy(), H.copy(), dig.copy()
    kp2[now + 1:] += rng.normal(0, 200, kp2[now + 1:].shape)
    ball2[now + 1:] += rng.normal(0, 200, ball2[now + 1:].shape)
    H2[now + 1:] += rng.normal(0, 0.1, H2[now + 1:].shape)
    dig2[:, k + 11:] += rng.normal(0, 5, dig2[:, k + 11:].shape)
    _same(ref, _feats(kp2, ball2, H2, dig2, k))


def test_future_change_is_detected_when_frame_included():
    kp, ball, H, dig = _scene()
    a = _feats(kp, ball, H, dig, 2)
    ball2 = ball.copy()
    ball2[C + 2] += 80.0
    b = _feats(kp, ball2, H, dig, 2)
    assert not np.isclose(a["post_vx"], b["post_vx"])


def test_ball_after_contact_missing_before_contact():
    kp, ball, H, dig = _scene()
    f = _feats(kp, ball, H, dig, 0)
    assert all(np.isnan(f[c]) for c in BALL)


def test_mirroring_right_attack_matches_left():
    kp, ball, H, dig = _scene(3)
    H = np.full_like(H, np.nan)  # no stabilisation: pure image geometry
    left = _feats(kp, ball, H, dig, 2, mirror=1.0)
    kp_r = kp.copy()
    kp_r[..., 0] = -(W_IMG - kp[..., 0])  # what kinematics stores for a flipped image
    ball_r = ball.copy()
    ball_r[:, 0] = W_IMG - ball[:, 0]
    right = _feats(kp_r, ball_r, H, dig, 2, mirror=-1.0)
    _same(left, right)


def test_match_attacker_uses_box_normalised_pose():
    rng = np.random.default_rng(1)
    kpts = rng.uniform(100, 700, (3, 41, 17, 3)).astype(np.float32)
    kpts[..., 2] = 0.9
    box = np.array([200.0, 100.0, 300.0, 400.0])
    norm = np.full((20, 17, 3), np.nan)
    for s, f in enumerate(range(C - 10, C + 10)):
        norm[s, :, 0] = (kpts[2, f, :, 0] - box[0]) / (box[2] - box[0])
        norm[s, :, 1] = (kpts[2, f, :, 1] - box[1]) / (box[3] - box[1])
    assert match_attacker(kpts, norm, C, 1.0) == 2
    flipped = norm.copy()
    flipped[..., 0] = 1.0 - norm[..., 0]
    assert match_attacker(kpts, flipped, C, -1.0) == 2


def test_stabilise_upto_hides_future():
    _, ball, H, _ = _scene()
    b = stabilise_upto(ball, H, 10)
    assert np.isnan(b[11:]).all() and np.isfinite(b[:11]).all()
