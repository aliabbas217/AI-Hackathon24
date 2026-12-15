"""Run a trained model over held-out videos and aggregate metrics (per fold and across folds)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from actseg.metrics import SegmentationMeter, edit_score, frame_accuracy


@torch.no_grad()
def predict_video(model, feats: torch.Tensor, device: str) -> np.ndarray:
    """feats (D, T) -> predicted labels (T,)."""
    model.eval()
    x = feats.unsqueeze(0).to(device)
    mask = torch.ones(1, 1, x.shape[2], device=device)
    out = model(x, mask)
    if isinstance(out, (list, tuple)):
        out = out[-1]
    return out.argmax(1).squeeze(0).cpu().numpy()


def evaluate_model(model, dataset, num_classes: int, mapping: dict[str, int], device: str,
                   return_predictions: bool = False) -> dict:
    bg = [mapping["background"]] if "background" in mapping else []
    meter = SegmentationMeter(num_classes, bg_class=bg)
    names = [n for n, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    per_video, preds = {}, {}
    for i in range(len(dataset)):
        feats, labels, name = dataset[i]
        pred = predict_video(model, feats, device)
        gt = labels.numpy()
        meter.update(pred, gt)
        per_video[name] = {"acc": 100 * frame_accuracy(pred, gt), "edit": edit_score(pred, gt, bg)}
        preds[name] = (pred, gt)
    out = {
        "summary": meter.summary(),
        "per_class_acc": dict(zip(names, [None if np.isnan(v) else 100 * float(v) for v in meter.per_class_accuracy()])),
        "confusion": meter.cm,
        "class_names": names,
        "per_video": per_video,
    }
    if return_predictions:
        out["predictions"] = preds
    return out


def aggregate_folds(fold_metrics: list[dict]) -> dict:
    """Mean/std of per-fold summaries plus pooled confusion matrix and per-class accuracy."""
    keys = list(fold_metrics[0]["summary"])
    agg = {k: {"mean": float(np.mean([m["summary"][k] for m in fold_metrics])),
               "std": float(np.std([m["summary"][k] for m in fold_metrics]))} for k in keys}
    cm = np.sum([np.asarray(m["confusion"]) for m in fold_metrics], axis=0)
    support = cm.sum(1)
    names = fold_metrics[0]["class_names"]
    per_class = {n: (100 * float(cm[i, i] / support[i]) if support[i] else None) for i, n in enumerate(names)}
    return {"folds": len(fold_metrics), "summary": agg, "per_class_acc": per_class, "confusion": cm,
            "class_names": names}


def load_experiment(exp_dir: str | Path) -> list[dict]:
    """Load every ``seed*/split*/metrics.json`` of an experiment directory."""
    files = sorted(Path(exp_dir).glob("seed*/split*/metrics.json"))
    if not files:
        raise FileNotFoundError(f"no metrics.json under {exp_dir}")
    return [json.loads(f.read_text()) for f in files]
