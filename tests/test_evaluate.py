import json

import numpy as np
import pytest
import torch

from actseg.evaluate import aggregate_folds, evaluate_model, load_experiment
from actseg.report import per_class_table, plot_confusion, results_table

MAPPING = {"background": 0, "take": 1, "open": 2}


class _Oracle(torch.nn.Module):
    """Returns logits that reproduce the labels stashed in ``self.labels`` (for deterministic eval tests)."""

    def __init__(self, labels):
        super().__init__()
        self.labels = labels

    def forward(self, x, mask):
        return torch.nn.functional.one_hot(self.labels, 3).T.float().unsqueeze(0) * 10


class _DS:
    def __init__(self, labels):
        self.labels = labels

    def __len__(self):
        return 1

    def __getitem__(self, i):
        return torch.zeros(4, len(self.labels)), self.labels, "S1_Cheese_C1"


def test_evaluate_model_perfect_oracle():
    labels = torch.tensor([0, 0, 1, 1, 1, 2, 2])
    res = evaluate_model(_Oracle(labels), _DS(labels), 3, MAPPING, "cpu", return_predictions=True)
    assert res["summary"]["acc"] == 100.0 and res["summary"]["edit"] == 100.0 and res["summary"]["f1@50"] == 100.0
    assert np.trace(res["confusion"]) == 7
    assert res["per_class_acc"]["take"] == 100.0
    assert res["predictions"]["S1_Cheese_C1"][0].tolist() == labels.tolist()


def test_evaluate_model_imperfect():
    gt = torch.tensor([0, 1, 1, 1, 2, 2])
    pred = torch.tensor([0, 1, 1, 2, 2, 2])
    res = evaluate_model(_Oracle(pred), _DS(gt), 3, MAPPING, "cpu")
    assert res["summary"]["acc"] == pytest.approx(100 * 5 / 6)
    assert res["per_class_acc"]["take"] == pytest.approx(100 * 2 / 3)


def _fake_exp(tmp_path, accs):
    for i, a in enumerate(accs, 1):
        d = tmp_path / "seed0" / f"split{i}"
        d.mkdir(parents=True)
        cm = np.array([[5, 0, 0], [0, 4, 1], [0, 1, 4]])
        m = {"summary": {"acc": a, "edit": 50.0, "f1@10": 60.0, "f1@25": 55.0, "f1@50": 40.0},
             "confusion": cm.tolist(), "class_names": ["background", "take", "open"], "n_params": 1000,
             "train_seconds": 3.0}
        (d / "metrics.json").write_text(json.dumps(m))
    return tmp_path


def test_aggregate_and_tables(tmp_path):
    d = tmp_path / "e"
    d.mkdir()
    _fake_exp(d, [70.0, 80.0])
    agg = aggregate_folds(load_experiment(d))
    assert agg["summary"]["acc"]["mean"] == 75.0 and agg["summary"]["acc"]["std"] == 5.0
    assert np.asarray(agg["confusion"]).sum() == 30
    assert "75.0 ± 5.0" in results_table({"demo": d})
    assert "take" in per_class_table(d)
    plot_confusion(d, tmp_path / "cm.png")
    assert (tmp_path / "cm.png").stat().st_size > 0
