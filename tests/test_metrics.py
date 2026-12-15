import numpy as np
import pytest

from actseg.metrics import (SegmentationMeter, confusion_matrix, edit_score, f_score,
                            f1_from_counts, frame_accuracy, get_segments, levenshtein)


def test_get_segments_basic_and_bg():
    labels = [0, 0, 1, 1, 1, 2, 0]
    assert get_segments(labels) == [(0, 0, 2), (1, 2, 5), (2, 5, 6), (0, 6, 7)]
    assert get_segments(labels, bg_class=[0]) == [(1, 2, 5), (2, 5, 6)]
    assert get_segments([]) == []


def test_frame_accuracy():
    assert frame_accuracy([1, 1, 2, 2], [1, 2, 2, 2]) == 0.75
    with pytest.raises(ValueError):
        frame_accuracy([1], [1, 2])


def test_levenshtein_known_values():
    assert levenshtein([1, 2, 3], [1, 2, 3], norm=False) == 0
    assert levenshtein([1, 2, 3], [1, 3], norm=False) == 1
    assert levenshtein([], [1, 2], norm=False) == 2
    assert levenshtein([1, 2], [3, 4]) == 0.0


def test_edit_score_perfect_and_oversegmented():
    gt = [1] * 10 + [2] * 10
    assert edit_score(gt, gt) == 100.0
    pred = list(gt)
    pred[4] = 2
    # pred segments [1,2,1,2] vs gt [1,2] -> distance 2, normalised by 4 -> 50
    assert edit_score(pred, gt) == pytest.approx(50.0)


def test_edit_score_ignores_background():
    gt = [0, 1, 1, 0, 2, 2]
    pred = [0, 0, 1, 1, 2, 2]
    assert edit_score(pred, gt, bg_class=[0]) == 100.0


def test_f_score_iou_threshold():
    gt = [1] * 10 + [2] * 10
    pred = [1] * 6 + [2] * 14  # IoU 0.6 and 10/14
    assert f_score(pred, gt, 0.5) == (2, 0, 0)
    assert f_score(pred, gt, 0.75) == (0, 2, 2)


def test_f_score_wrong_class_never_matches_and_no_double_hit():
    gt = [1] * 10
    assert f_score([2] * 10, gt, 0.1) == (0, 1, 1)
    pred = [1] * 5 + [2] * 1 + [1] * 4  # two class-1 segments, one GT segment
    assert f_score(pred, gt, 0.1) == (1, 2, 0)


def test_f1_from_counts():
    assert f1_from_counts(0, 0, 0) == 0.0
    assert f1_from_counts(2, 0, 0) == 100.0
    assert f1_from_counts(1, 1, 1) == pytest.approx(50.0)


def test_confusion_matrix_rows_are_ground_truth():
    cm = confusion_matrix([0, 1, 1], [0, 0, 1], 2)
    assert cm.tolist() == [[1, 1], [0, 1]]


def test_meter_summary_pools_f1_counts():
    m = SegmentationMeter(3, bg_class=[0])
    gt = np.array([0, 1, 1, 1, 2, 2])
    m.update(gt, gt)
    m.update(np.array([0, 1, 1, 1, 1, 1]), gt)
    s = m.summary()
    assert s["acc"] == pytest.approx(100 * 10 / 12)
    assert set(s) == {"acc", "edit", "f1@10", "f1@25", "f1@50"}
    assert s["edit"] == pytest.approx(75.0)  # mean of 100 and 50
    assert 0 < s["f1@50"] < 100
    assert m.per_class_accuracy()[2] == 0.5


def test_edit_score_is_symmetric_and_in_range():
    a, b = [1, 1, 2, 3, 3], [1, 2, 2, 2, 3]
    assert edit_score(a, b) == pytest.approx(edit_score(b, a))
    assert 0 <= edit_score(a, b) <= 100


def test_f_score_background_segments_are_ignored():
    gt = [0] * 5 + [1] * 5
    assert f_score([0] * 3 + [1] * 7, gt, 0.5, bg_class=[0]) == (1, 0, 0)


def test_confusion_matrix_row_sums_equal_class_support():
    gt = np.array([0, 0, 1, 2, 2, 2])
    pred = np.array([0, 1, 1, 2, 0, 2])
    cm = confusion_matrix(pred, gt, 3)
    assert cm.sum(1).tolist() == [2, 1, 3] and cm.sum() == len(gt)
