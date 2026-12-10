import numpy as np
import pandas as pd
import pytest

from conftest import needs_extras, needs_raw
from vbghost.io import annotations as ann
from vbghost.io.ball import load_ball, parse_ball_file
from vbghost.io.frames import frame_path, load_frame
from vbghost.io.tracks import ACTION_LABELS, list_tracked_clips, load_tracks, parse_tracks_file


def _write_tracks(path, clip):
    lines = []
    for tid in (0, 1):
        for f in range(clip - 10, clip + 10):
            action = "spiking" if (tid == 1 and f == clip) else "standing"
            lost = 1 if (tid == 0 and f == clip + 9) else 0
            lines.append(f"{tid} {10 + f - clip} 20 {30 + tid} 60 {f} {lost} {tid} 1 {action}")
    path.write_text("\n".join(lines) + "\n")


def test_parse_tracks_synthetic(tmp_path):
    p = tmp_path / "t.txt"
    _write_tracks(p, 500)
    t = parse_tracks_file(p, 1, 500)
    assert t.boxes.shape == (2, 41, 4)
    assert list(t.track_ids) == [0, 1]
    assert np.isnan(t.boxes[:, :10]).all() and np.isnan(t.boxes[:, 30:]).all()
    assert t.present[:, 10:30].all() and not t.present[:, 30:].any()
    np.testing.assert_allclose(t.boxes[0, 20], [10, 20, 30, 60])
    assert t.actions == ("standing", "spiking")
    assert t.lost[0, 29] and np.isnan(t.boxes[0, 29]).all()
    assert not np.isnan(parse_tracks_file(p, 1, 500, nan_lost=False).boxes[0, 29]).any()
    assert t.grouping[1, 15] and not t.grouping[0, 15]
    np.testing.assert_allclose(t.feet()[0, 20], [20, 60])


def test_parse_tracks_bad(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("0 1 2 3\n")
    with pytest.raises(ValueError):
        parse_tracks_file(p, 1, 500)


def test_parse_ball(tmp_path):
    p = tmp_path / "b.txt"
    rows = ["0 0" if i in (3, 4) else f"{i} {2 * i}" for i in range(41)]
    p.write_text("\n".join(rows) + "\n")
    b = parse_ball_file(p)
    assert b.shape == (41, 2) and np.isnan(b[3:5]).all()
    np.testing.assert_allclose(b[10], [10, 20])
    p.write_text("1 2\n")
    with pytest.raises(ValueError):
        parse_ball_file(p)


def test_annotation_line_both_orders():
    rec, pls = ann.parse_annotation_line("123.jpg r-pass 1 2 3 4 digging 5 6 7 8 standing", 4)
    assert rec == {"vid": 4, "clip": 123, "group_activity": "r_pass",
                   "group_activity_raw": "r-pass", "n_players": 2}
    assert (pls[0]["x2"], pls[0]["y2"], pls[0]["action"]) == (4, 6, "digging")
    _, pls2 = ann.parse_annotation_line("123.jpg l_spike spiking 1 2 3 4", 4)
    assert (pls2[0]["x1"], pls2[0]["y2"], pls2[0]["action"]) == (1, 6, "spiking")
    with pytest.raises(ValueError):
        ann.parse_annotation_line("123.jpg l_spike 1 2 3", 4)


def test_list_clips_synthetic(tmp_path):
    for vid, text in ((2, "300.jpg l_set\n100.jpg r_spike 1 2 3 4 spiking\n"), (1, "50.jpg l-pass\n")):
        (tmp_path / str(vid)).mkdir()
        (tmp_path / str(vid) / "annotations.txt").write_text(text)
    clips = ann.list_clips(tmp_path)
    assert list(zip(clips["vid"], clips["clip"], clips["group_activity"])) == [
        (1, 50, "l_pass"), (2, 100, "r_spike"), (2, 300, "l_set")]
    players = ann.load_all_annotations(tmp_path).players
    assert len(players) == 1 and players.iloc[0]["action"] == "spiking"


def test_frame_path(tmp_path):
    p = frame_path(3, 1000, 0, raw_root=tmp_path)
    assert p == tmp_path / "3" / "1000" / "980.jpg"
    with pytest.raises(IndexError):
        frame_path(3, 1000, 41, raw_root=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_frame(3, 1000, 20, raw_root=tmp_path)


def test_load_frame_synthetic(tmp_path):
    import cv2

    d = tmp_path / "3" / "1000"
    d.mkdir(parents=True)
    cv2.imwrite(str(d / "1000.jpg"), np.zeros((8, 10, 3), np.uint8))
    assert load_frame(3, 1000, 20, raw_root=tmp_path).shape == (8, 10, 3)


REAL_CLIPS = [(0, 13286), (0, 13336), (0, 13361)]


@needs_extras
@pytest.mark.real_extras
@pytest.mark.parametrize("vid,clip", REAL_CLIPS)
def test_real_tracks_and_ball(vid, clip):
    t = load_tracks(vid, clip)
    assert 8 <= t.n_tracks <= 13
    assert t.present[:, 10:30].all() and not t.present[:, :10].any() and not t.present[:, 30:].any()
    assert set(t.actions) <= set(ACTION_LABELS)
    ok = ~np.isnan(t.boxes[:, 20]).any(axis=1)
    assert (t.boxes[ok, 20, 2] > t.boxes[ok, 20, 0]).all()
    b = load_ball(vid, clip)
    assert b.shape == (41, 2)
    assert (~np.isnan(b).any(axis=1)).sum() >= 1


@needs_extras
@pytest.mark.real_extras
def test_list_tracked_clips_real():
    clips = list_tracked_clips()
    assert len(clips) >= 4800 and clips == sorted(clips)


@needs_raw
@pytest.mark.raw_dataset
def test_real_annotations():
    clips = ann.list_clips()
    # Full dataset: 4830 clips over 55 videos (~88/video); tolerate partial extraction.
    assert len(clips) > 50 * clips.vid.nunique()
    assert set(clips.group_activity) <= set(ann.GROUP_ACTIVITIES)
    assert isinstance(clips, pd.DataFrame)
