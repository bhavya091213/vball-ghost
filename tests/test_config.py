from pathlib import Path

import pytest

from vbghost import config


def test_data_root_env(monkeypatch, tmp_path):
    monkeypatch.setenv(config.ENV_DATA_ROOT, str(tmp_path))
    assert config.data_root() == tmp_path
    assert config.ball_file(3, 1234) == tmp_path / "extras/ball/volleyball_ball_annotation/3/1234.txt"
    assert config.tracking_file(3, 1234).name == "1234.txt"
    monkeypatch.delenv(config.ENV_DATA_ROOT)
    assert config.data_root() == config.DEFAULT_DATA_ROOT


def test_frame_index_roundtrip():
    assert config.frame_index(1000, 1000) == 20
    assert config.frame_index(1000, 980) == 0
    assert config.frame_id(1000, 40) == 1020


def _make_raw(base: Path) -> Path:
    # Real Kaggle layout: a lone numeric ``versions\1`` level above the videos dir.
    root = base / "datasets" / "x" / "volleyball" / "versions" / "1" / "volleyball_" / "videos"
    (root / "7").mkdir(parents=True)
    (root / "7" / "annotations.txt").write_text("100.jpg l_spike\n")
    return root


def test_find_raw_root_found(tmp_path):
    root = _make_raw(tmp_path)
    assert config.find_raw_root(tmp_path, use_cache=False) == root
    assert config.find_raw_root(tmp_path) == root
    assert config.raw_dataset_available(tmp_path)


def test_find_raw_root_absent(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    with pytest.raises(config.RawDatasetNotFoundError):
        config.find_raw_root(tmp_path)
    assert not config.raw_dataset_available(tmp_path)
    with pytest.raises(config.RawDatasetNotFoundError):
        config.find_raw_root(tmp_path / "missing")
