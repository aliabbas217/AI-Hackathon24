"""Segmentation metrics: frame accuracy, segmental edit score, segmental F1@k.

Conventions follow MS-TCN (Farha and Gall, CVPR 2019): sequences are 1-D integer
arrays with one label per frame. Labels listed in ``bg_class`` count for frame
accuracy but are skipped when extracting segments for edit score and F1.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def get_segments(labels: Sequence[int], bg_class: Iterable[int] = ()) -> list[tuple[int, int, int]]:
    """Return ``(label, start, end)`` runs (end exclusive), skipping ``bg_class`` labels."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return []
    bg = set(int(b) for b in bg_class)
    change = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(labels)]])
    return [(int(labels[s]), int(s), int(e)) for s, e in zip(starts, ends) if int(labels[s]) not in bg]


def frame_accuracy(pred: Sequence[int], gt: Sequence[int]) -> float:
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {gt.shape}")
    return float((pred == gt).mean()) if gt.size else 0.0


def levenshtein(a: Sequence[int], b: Sequence[int], norm: bool = True) -> float:
    """Edit distance between two label sequences; normalised to a 0-100 score if ``norm``."""
    n, m = len(a), len(b)
    d = np.zeros((m + 1, n + 1))
    d[0, :] = np.arange(n + 1)
    d[:, 0] = np.arange(m + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if b[i - 1] == a[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    if norm:
        denom = max(n, m)
        return float((1 - d[m, n] / denom) * 100) if denom else 100.0
    return float(d[m, n])


def edit_score(pred: Sequence[int], gt: Sequence[int], bg_class: Iterable[int] = ()) -> float:
    """Segmental edit score (0-100) over the ordered segment label sequences."""
    p = [s[0] for s in get_segments(pred, bg_class)]
    g = [s[0] for s in get_segments(gt, bg_class)]
    return levenshtein(p, g, norm=True)


def f_score(pred: Sequence[int], gt: Sequence[int], overlap: float, bg_class: Iterable[int] = ()) -> tuple[int, int, int]:
    """Return (tp, fp, fn) segment counts at IoU threshold ``overlap`` (MS-TCN greedy matching)."""
    ps, gs = get_segments(pred, bg_class), get_segments(gt, bg_class)
    tp = 0
    hit = np.zeros(len(gs), dtype=bool)
    for pl, pstart, pend in ps:
        best_iou, best_j = 0.0, -1
        for j, (gl, gstart, gend) in enumerate(gs):
            if gl != pl or hit[j]:
                continue
            inter = min(pend, gend) - max(pstart, gstart)
            union = max(pend, gend) - min(pstart, gstart)
            iou = inter / union if inter > 0 else 0.0
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= overlap:
            tp += 1
            hit[best_j] = True
    fp = len(ps) - tp
    fn = len(gs) - tp
    return tp, fp, fn


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) * 100 if prec + rec else 0.0


def confusion_matrix(pred: Sequence[int], gt: Sequence[int], num_classes: int) -> np.ndarray:
    """Rows = ground truth, columns = prediction."""
    pred, gt = np.asarray(pred), np.asarray(gt)
    idx = gt * num_classes + pred
    return np.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


class SegmentationMeter:
    """Accumulates dataset-level metrics over videos (F1 counts are pooled over all videos, as in MS-TCN)."""

    def __init__(self, num_classes: int, bg_class: Iterable[int] = (), overlaps: Sequence[float] = (0.10, 0.25, 0.50)):
        self.num_classes = num_classes
        self.bg_class = tuple(bg_class)
        self.overlaps = tuple(overlaps)
        self.correct = 0
        self.total = 0
        self.edits: list[float] = []
        self.counts = {o: [0, 0, 0] for o in self.overlaps}
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: Sequence[int], gt: Sequence[int]) -> None:
        pred, gt = np.asarray(pred), np.asarray(gt)
        self.correct += int((pred == gt).sum())
        self.total += int(gt.size)
        self.edits.append(edit_score(pred, gt, self.bg_class))
        for o in self.overlaps:
            tp, fp, fn = f_score(pred, gt, o, self.bg_class)
            c = self.counts[o]
            c[0] += tp
            c[1] += fp
            c[2] += fn
        self.cm += confusion_matrix(pred, gt, self.num_classes)

    def per_class_accuracy(self) -> np.ndarray:
        support = self.cm.sum(1)
        return np.where(support > 0, np.diag(self.cm) / np.maximum(support, 1), np.nan)

    def summary(self) -> dict:
        out = {
            "acc": 100.0 * self.correct / max(self.total, 1),
            "edit": float(np.mean(self.edits)) if self.edits else 0.0,
        }
        for o in self.overlaps:
            out[f"f1@{int(round(o * 100))}"] = f1_from_counts(*self.counts[o])
        return out
