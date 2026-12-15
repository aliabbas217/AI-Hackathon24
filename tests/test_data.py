import numpy as np
import pytest
import torch

from actseg.data import (GteaFeatureDataset, check_no_leakage, collate_pad, get_split, load_video,
                         parse_video_name, read_bundle, read_mapping)

MAPPING_TXT = "0 background\n1 take\n2 open\n"


@pytest.fixture()
def tiny_root(tmp_path):
    (tmp_path / "features").mkdir()
    (tmp_path / "groundTruth").mkdir()
    (tmp_path / "splits").mkdir()
    (tmp_path / "mapping.txt").write_text(MAPPING_TXT)
    rng = np.random.default_rng(0)
    lens = {"S1_Cheese_C1": 12, "S1_Tea_C1": 9, "S2_Cheese_C1": 15}
    for name, n in lens.items():
        np.save(tmp_path / "features" / f"{name}.npy", rng.normal(size=(8, n)).astype(np.float32))
        labels = ["background"] * 4 + ["take"] * (n - 8) + ["open"] * 4
        (tmp_path / "groundTruth" / f"{name}.txt").write_text("\n".join(labels) + "\n")
    (tmp_path / "splits" / "train.split1.bundle").write_text("S2_Cheese_C1.txt\n")
    (tmp_path / "splits" / "test.split1.bundle").write_text("S1_Cheese_C1.txt\nS1_Tea_C1.txt\n")
    return tmp_path


def test_parse_video_name():
    assert parse_video_name("S3_CofHoney_C1.txt") == {"subject": 3, "activity": "CofHoney", "take": 1}
    with pytest.raises(ValueError):
        parse_video_name("bad_name")


def test_read_mapping_and_bundle(tiny_root):
    assert read_mapping(tiny_root / "mapping.txt") == {"background": 0, "take": 1, "open": 2}
    assert read_bundle(tiny_root / "splits" / "test.split1.bundle") == ["S1_Cheese_C1", "S1_Tea_C1"]


def test_load_video_truncates_to_shorter(tiny_root):
    np.save(tiny_root / "features" / "S1_Tea_C1.npy", np.zeros((8, 7), dtype=np.float32))  # shorter than labels (9)
    v = load_video(tiny_root, "S1_Tea_C1", read_mapping(tiny_root / "mapping.txt"))
    assert v.features.shape == (8, 7) and v.labels.shape == (7,)


def test_dataset_item_and_feature_slice(tiny_root):
    m = read_mapping(tiny_root / "mapping.txt")
    ds = GteaFeatureDataset(tiny_root, ["S1_Cheese_C1"], m, feature_slice=slice(0, 3))
    x, y, name = ds[0]
    assert x.shape == (3, 12) and y.shape == (12,) and name == "S1_Cheese_C1"
    assert ds.in_dim == 3
    assert y[:4].tolist() == [0, 0, 0, 0] and y[-1].item() == 2


def test_sample_rate_subsamples_consistently(tiny_root):
    m = read_mapping(tiny_root / "mapping.txt")
    ds = GteaFeatureDataset(tiny_root, ["S2_Cheese_C1"], m, train=False, sample_rate=2)
    x, y, _ = ds[0]
    assert x.shape[1] == y.shape[0] == 8


def test_collate_pad_masks_and_ignore_index(tiny_root):
    m = read_mapping(tiny_root / "mapping.txt")
    ds = GteaFeatureDataset(tiny_root, ["S1_Cheese_C1", "S1_Tea_C1"], m)
    x, y, mask, names = collate_pad([ds[0], ds[1]])
    assert x.shape == (2, 8, 12) and mask.shape == (2, 1, 12)
    assert mask[1].sum() == 9 and (y[1, 9:] == -100).all() and (y[1, :9] >= 0).all()
    assert x[1, :, 9:].abs().sum() == 0


def test_get_split_no_leakage(tiny_root):
    train, test = get_split(tiny_root, 1)
    assert not set(train) & set(test)


def test_leakage_detection():
    with pytest.raises(AssertionError, match="both train and test"):
        check_no_leakage(["S1_Cheese_C1"], ["S1_Cheese_C1"])
    with pytest.raises(AssertionError, match="subjects"):
        check_no_leakage(["S1_Cheese_C1"], ["S1_Tea_C1"])
    with pytest.raises(AssertionError, match="duplicate"):
        check_no_leakage(["S1_Cheese_C1", "S1_Cheese_C1"], ["S2_Tea_C1"])
    check_no_leakage(["S1_Cheese_C1"], ["S2_Cheese_C1"])


import os
from pathlib import Path

_REAL = Path(os.environ.get("GTEA_ROOT", "data/gtea"))


@pytest.mark.skipif(not (_REAL / "mapping.txt").exists(), reason="real GTEA data not downloaded")
def test_real_dataset_splits_are_loso_and_cover_all_videos():
    mapping = read_mapping(_REAL / "mapping.txt")
    assert len(mapping) == 11 and mapping["background"] == 10
    seen_test = []
    for s in range(1, 5):
        train, test = get_split(_REAL, s)
        assert len(train) == 21 and len(test) == 7
        assert {parse_video_name(v)["subject"] for v in test} == {s}
        seen_test += test
    assert len(set(seen_test)) == 28  # every video is held out exactly once


def test_features_dir_selects_alternative_feature_set(tiny_root):
    m = read_mapping(tiny_root / "mapping.txt")
    (tiny_root / "features_alt").mkdir()
    np.save(tiny_root / "features_alt" / "S1_Cheese_C1.npy", np.ones((5, 12), dtype=np.float32))
    ds = GteaFeatureDataset(tiny_root, ["S1_Cheese_C1"], m, features_dir="features_alt")
    assert ds.in_dim == 5 and ds[0][0].shape == (5, 12)
