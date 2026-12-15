"""Tables and figures from finished experiments (``runs/<exp>/split*/``)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from actseg.evaluate import aggregate_folds, load_experiment

COLS = [("acc", "Acc"), ("edit", "Edit"), ("f1@10", "F1@10"), ("f1@25", "F1@25"), ("f1@50", "F1@50")]


def results_table(exps: dict[str, str | Path]) -> str:
    """Markdown table, mean +/- std across folds. ``exps`` maps display name -> experiment dir."""
    lines = ["| Experiment | Runs (seeds x folds) | " + " | ".join(c for _, c in COLS) + " | Params | Train s/fold |",
             "|---|---|" + "---|" * (len(COLS) + 2)]
    for name, d in exps.items():
        folds = load_experiment(d)
        agg = aggregate_folds(folds)["summary"]
        cells = [f"{agg[k]['mean']:.1f} ± {agg[k]['std']:.1f}" for k, _ in COLS]
        params = folds[0].get("n_params", 0)
        secs = np.mean([f.get("train_seconds", 0.0) for f in folds])
        lines.append(f"| {name} | {len(folds)} | " + " | ".join(cells) + f" | {params/1e6:.2f}M | {secs:.0f} |")
    return "\n".join(lines)


def per_class_table(exp_dir: str | Path) -> str:
    agg = aggregate_folds(load_experiment(exp_dir))
    cm = np.asarray(agg["confusion"])
    lines = ["| Class | Frames (GT) | Frame acc (%) |", "|---|---|---|"]
    for i, n in enumerate(agg["class_names"]):
        acc = agg["per_class_acc"][n]
        lines.append(f"| {n} | {int(cm[i].sum())} | {'n/a' if acc is None else f'{acc:.1f}'} |")
    return "\n".join(lines)


def plot_confusion(exp_dir: str | Path, out: str | Path, title: str = "") -> None:
    agg = aggregate_folds(load_experiment(exp_dir))
    cm = np.asarray(agg["confusion"], dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    names = agg["class_names"]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(title or "Row-normalised confusion matrix (pooled over 4 folds)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_timeline(exp_dir: str | Path, video: str, out: str | Path, class_names: list[str]) -> None:
    """Ground truth vs prediction colour bars for one held-out video."""
    for split_dir in sorted(Path(exp_dir).glob("seed*/split*")):
        npz = split_dir / "predictions.npz"
        if not npz.exists():
            continue
        data = np.load(npz)
        if video in data.files:
            pred, gt = data[video]
            break
    else:
        raise KeyError(f"{video} not found under {exp_dir}")
    cmap = plt.get_cmap("tab20", len(class_names))
    fig, axes = plt.subplots(2, 1, figsize=(11, 2.2), sharex=True)
    for ax, seq, lab in zip(axes, (gt, pred), ("GT", "Pred")):
        ax.imshow(seq[None], aspect="auto", cmap=cmap, vmin=0, vmax=len(class_names) - 1, interpolation="nearest")
        ax.set_yticks([0], [lab])
    axes[1].set_xlabel("frame (15 fps)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(class_names))]
    fig.legend(handles, class_names, ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_bars(exps: dict[str, str | Path], out: str | Path, metric: str = "edit") -> None:
    names, means, stds = [], [], []
    for name, d in exps.items():
        s = aggregate_folds(load_experiment(d))["summary"][metric]
        names.append(name)
        means.append(s["mean"])
        stds.append(s["std"])
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(names)), 4))
    ax.bar(range(len(names)), means, yerr=stds, capsize=3, color="#4c78a8")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_ylabel(metric)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
