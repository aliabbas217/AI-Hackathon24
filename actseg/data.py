"""GTEA data loading in the MS-TCN layout that the upstream ``dataloader/action_dataloader.py`` expects.

Layout under ``data/gtea``::

    features/<video>.npy        float array (D, T): per-frame I3D features (T frames @ 15 fps)
    groundTruth/<video>.txt     one action-name line per frame
    mapping.txt                 "<idx> <action name>" per line (11 classes incl. background)
    splits/train.split{1..4}.bundle, splits/test.split{1..4}.bundle   "<video>.txt" per line

Video names look like ``S1_Cheese_C1`` = subject 1, activity Cheese, camera/take C1. The four
splits are leave-one-subject-out folds: every video of one subject is the test set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

BACKGROUND = "background"
_VIDEO_RE = re.compile(r"^S(?P<subject>\d+)_(?P<activity>[A-Za-z]+)_C(?P<take>\d+)$")


def parse_video_name(name: str) -> dict:
    """``S2_Coffee_C1`` -> ``{"subject": 2, "activity": "Coffee", "take": 1}``."""
    m = _VIDEO_RE.match(name.removesuffix(".txt").removesuffix(".npy"))
    if not m:
        raise ValueError(f"unexpected GTEA video name: {name!r}")
    return {"subject": int(m["subject"]), "activity": m["activity"], "take": int(m["take"])}


def read_mapping(path: str | Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit():
            mapping[parts[1]] = int(parts[0])
    if not mapping:
        raise ValueError(f"no classes parsed from {path}")
    return mapping


def read_bundle(path: str | Path) -> list[str]:
    """Video ids (without extension) listed in a ``*.bundle`` split file."""
    return [Path(l.strip()).stem for l in Path(path).read_text().splitlines() if l.strip()]


@dataclass
class Video:
    name: str
    features: np.ndarray  # (D, T) float32
    labels: np.ndarray  # (T,) int64


def load_video(root: str | Path, name: str, mapping: dict[str, int], features_dir: str = "features") -> Video:
    root = Path(root)
    feats = np.load(root / features_dir / f"{name}.npy").astype(np.float32)
    lines = (root / "groundTruth" / f"{name}.txt").read_text().splitlines()
    lines = [l for l in lines if l.strip()]
    labels = np.array([mapping[l.strip()] for l in lines], dtype=np.int64)
    t = min(feats.shape[1], len(labels))  # MS-TCN convention: truncate to the shorter of the two
    return Video(name, feats[:, :t], labels[:t])


class GteaFeatureDataset(Dataset):
    """Whole-video dataset of pre-extracted features.

    ``feature_slice`` selects feature channels (e.g. ``slice(0, 1024)`` for one I3D stream).
    ``sample_rate`` > 1 temporally subsamples; in training mode the start offset is random, which
    acts as temporal augmentation (as in MS-TCN).
    """

    def __init__(self, root: str | Path, videos: Sequence[str], mapping: dict[str, int], train: bool = False,
                 sample_rate: int = 1, feature_slice: slice | None = None, features_dir: str = "features"):
        self.root = Path(root)
        self.mapping = mapping
        self.train = train
        self.sample_rate = sample_rate
        self.feature_slice = feature_slice or slice(None)
        self.videos = [load_video(root, v, mapping, features_dir) for v in videos]

    def __len__(self) -> int:
        return len(self.videos)

    @property
    def in_dim(self) -> int:
        return self.videos[0].features[self.feature_slice].shape[0]

    def __getitem__(self, i: int):
        v = self.videos[i]
        feats = v.features[self.feature_slice]
        labels = v.labels
        if self.sample_rate > 1:
            off = np.random.randint(self.sample_rate) if self.train else 0
            feats, labels = feats[:, off::self.sample_rate], labels[off::self.sample_rate]
        return torch.from_numpy(np.ascontiguousarray(feats)), torch.from_numpy(labels), v.name


def collate_pad(batch):
    """Pad to the longest video; returns feats (B,D,T), labels (B,T) padded with -100, mask (B,1,T), names."""
    feats, labels, names = zip(*batch)
    T = max(f.shape[1] for f in feats)
    B, D = len(feats), feats[0].shape[0]
    x = torch.zeros(B, D, T)
    y = torch.full((B, T), -100, dtype=torch.long)
    mask = torch.zeros(B, 1, T)
    for i, (f, l) in enumerate(zip(feats, labels)):
        n = f.shape[1]
        x[i, :, :n], y[i, :n], mask[i, :, :n] = f, l, 1.0
    return x, y, mask, list(names)


def get_split(root: str | Path, split: int) -> tuple[list[str], list[str]]:
    root = Path(root)
    train = read_bundle(root / "splits" / f"train.split{split}.bundle")
    test = read_bundle(root / "splits" / f"test.split{split}.bundle")
    check_no_leakage(train, test)
    return train, test


def check_no_leakage(train: Sequence[str], test: Sequence[str]) -> None:
    """Raise if any video, or any *subject*, appears in both train and test (leave-one-subject-out)."""
    if len(set(train)) != len(train) or len(set(test)) != len(test):
        raise AssertionError("duplicate video within a split")
    overlap = set(train) & set(test)
    if overlap:
        raise AssertionError(f"videos in both train and test: {sorted(overlap)}")
    subj_overlap = {parse_video_name(v)["subject"] for v in train} & {parse_video_name(v)["subject"] for v in test}
    if subj_overlap:
        raise AssertionError(f"subjects in both train and test: {sorted(subj_overlap)}")
