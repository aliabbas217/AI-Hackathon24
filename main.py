"""Entry point for the GTEA action-segmentation pipeline.

    uv run python main.py prepare --zip data-dl/gtea.zip --out data
    uv run python main.py extract --backbone resnet18 --data-root data/gtea
    uv run python main.py train --exp mstcn_both --seeds 0 1 2
    uv run python main.py train --exp mstcn_both --split 1 --epochs 5      # quick smoke run
    uv run python main.py report --out docs/results
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_prepare(a):
    from actseg.prepare import extract_zip, find_root, verify_dataset

    if a.zip:
        root = extract_zip(a.zip, a.out)
    else:
        root = find_root(a.out)
    summary = verify_dataset(root)
    print(f"dataset root: {root}")
    print(json.dumps(summary, indent=2, default=str))


def cmd_extract(a):
    import torch

    from actseg.backbones import extract_dataset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in a.backbone:
        extract_dataset(name, a.data_root, device, a.batch_size, a.limit)


def cmd_train(a):
    from actseg.experiments import DEFAULT_SEEDS, EXPERIMENTS
    from actseg.train import Config, run_fold

    names = list(EXPERIMENTS) if a.exp == "all" else [a.exp]
    seeds = a.seeds or list(DEFAULT_SEEDS)
    splits = [a.split] if a.split else [1, 2, 3, 4]
    for name in names:
        for seed in seeds:
            for split in splits:
                kw = dict(EXPERIMENTS[name])
                cfg = Config(data_root=a.data_root, out_dir=a.out_dir, exp=name, split=split, seed=seed, **kw)
                if a.epochs:
                    cfg.epochs = a.epochs
                cfg.resume = a.resume
                res = run_fold(cfg)
                s = res["summary"]
                print(f"{name} seed={seed} split={split} acc={s['acc']:.1f} edit={s['edit']:.1f} "
                      f"f1@10/25/50={s['f1@10']:.1f}/{s['f1@25']:.1f}/{s['f1@50']:.1f} "
                      f"({res['train_seconds']:.0f}s)", flush=True)


def cmd_report(a):
    from actseg import report
    from actseg.data import read_mapping
    from actseg.experiments import EXPERIMENTS

    runs = Path(a.out_dir)
    exps = {n: runs / n for n in EXPERIMENTS if any((runs / n).glob("seed*/split*/metrics.json"))}
    if not exps:
        sys.exit(f"no finished experiments under {runs}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(report.results_table(exps) + "\n", encoding="utf-8")
    for n, d in exps.items():
        (out / f"per_class_{n}.md").write_text(report.per_class_table(d) + "\n", encoding="utf-8")
        report.plot_confusion(d, out / f"confusion_{n}.png", title=f"{n}: pooled confusion matrix")
    report.plot_ablation_bars(exps, out / "ablation_edit.png", "edit")
    report.plot_ablation_bars(exps, out / "ablation_f1_50.png", "f1@50")
    names = list(read_mapping(Path(a.data_root) / "mapping.txt"))
    for n in ("mlp_both", "mstcn_both"):
        if n in exps:
            report.plot_timeline(exps[n], a.timeline_video, out / f"timeline_{n}.png", names)
    print((out / "results.md").read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="extract + verify the MS-TCN-format GTEA package")
    pp.add_argument("--zip", help="path to gtea.zip (omit to just verify an existing extraction)")
    pp.add_argument("--out", default="data", help="extraction directory (git-ignored)")
    pp.set_defaults(fn=cmd_prepare)

    pe = sub.add_parser("extract", help="frozen per-frame features from the raw videos with an upstream backbone")
    pe.add_argument("--backbone", nargs="+", required=True, choices=["resnet18", "resnet50", "dla34", "regnet-y-040"])
    pe.add_argument("--data-root", default="data/gtea")
    pe.add_argument("--batch-size", type=int, default=64)
    pe.add_argument("--limit", type=int, help="only the first N videos (smoke test)")
    pe.set_defaults(fn=cmd_extract)

    pt = sub.add_parser("train", help="train + evaluate one experiment preset on the 4 LOSO folds")
    pt.add_argument("--exp", required=True, help="preset name from actseg/experiments.py, or 'all'")
    pt.add_argument("--seeds", type=int, nargs="*")
    pt.add_argument("--split", type=int, choices=[1, 2, 3, 4])
    pt.add_argument("--epochs", type=int)
    pt.add_argument("--resume", action="store_true")
    pt.add_argument("--data-root", default="data/gtea")
    pt.add_argument("--out-dir", default="runs")
    pt.set_defaults(fn=cmd_train)

    pr = sub.add_parser("report", help="aggregate finished runs into tables and figures")
    pr.add_argument("--out-dir", default="runs")
    pr.add_argument("--out", default="docs/results")
    pr.add_argument("--data-root", default="data/gtea")
    pr.add_argument("--timeline-video", default="S2_Coffee_C1", help="held-out video for the GT/prediction strip")
    pr.set_defaults(fn=cmd_report)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
