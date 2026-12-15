"""Training loop for one leave-one-subject-out fold of GTEA action segmentation."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from actseg.data import GteaFeatureDataset, collate_pad, get_split, read_mapping
from actseg.models import build_model, forward_all
from actseg.utils import dump_json, load_checkpoint, save_checkpoint, seed_everything

FEATURE_SLICES = {"both": None, "rgb": slice(0, 1024), "flow": slice(1024, 2048)}


@dataclass
class Config:
    data_root: str = "data/gtea"
    out_dir: str = "runs"
    exp: str = "debug"
    model: str = "mstcn"
    model_kwargs: dict = field(default_factory=dict)
    feature: str = "both"  # both | rgb | flow (I3D channel halves; ignored for other feature dirs)
    features_dir: str = "features"  # sub-directory of data_root, e.g. features_resnet18
    split: int = 1
    epochs: int = 50
    batch_size: int = 1
    lr: float = 5e-4
    weight_decay: float = 0.0
    smooth_weight: float = 0.15  # weight of the truncated-MSE smoothing loss (MS-TCN)
    sample_rate: int = 1
    seed: int = 0
    amp: bool = True
    eval_every: int = 10  # logging only; never used for model selection
    resume: bool = False
    num_workers: int = 0


def sequence_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, smooth_weight: float) -> torch.Tensor:
    """Cross-entropy (ignore -100) + truncated-MSE temporal smoothing on log-probabilities."""
    logits = logits.float()
    ce = F.cross_entropy(logits, target, ignore_index=-100)
    if smooth_weight <= 0 or logits.size(2) < 2:
        return ce
    logp = F.log_softmax(logits, dim=1)
    diff = (logp[:, :, 1:] - logp[:, :, :-1].detach()).clamp(-4, 4) ** 2  # clamp(|d|, 4) -> d^2 <= 16
    m = mask[:, :, 1:] * mask[:, :, :-1]
    return ce + smooth_weight * (diff * m).sum() / (m.sum() * logits.size(1)).clamp(min=1)


def run_name(cfg: Config) -> str:
    return f"{cfg.exp}/seed{cfg.seed}/split{cfg.split}"


def run_fold(cfg: Config, device: str | None = None) -> dict:
    """Train on the train videos of ``cfg.split``, evaluate on the held-out subject. Returns metrics dict."""
    from actseg.evaluate import evaluate_model  # local import avoids a cycle

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg.seed)
    run_dir = Path(cfg.out_dir) / run_name(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)

    root = Path(cfg.data_root)
    mapping = read_mapping(root / "mapping.txt")
    num_classes = len(mapping)
    train_vids, test_vids = get_split(root, cfg.split)  # raises on any video/subject leakage
    fslice = FEATURE_SLICES[cfg.feature]
    train_ds = GteaFeatureDataset(root, train_vids, mapping, train=True, sample_rate=cfg.sample_rate, feature_slice=fslice,
                                features_dir=cfg.features_dir)
    test_ds = GteaFeatureDataset(root, test_vids, mapping, train=False, sample_rate=1, feature_slice=fslice,
                               features_dir=cfg.features_dir)
    g = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_pad,
                        num_workers=cfg.num_workers, generator=g)

    model = build_model(cfg.model, train_ds.in_dim, num_classes, **cfg.model_kwargs).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_params = sum(p.numel() for p in model.parameters())

    start_epoch = 0
    last = run_dir / "last.pt"
    if cfg.resume and last.exists():
        start_epoch = load_checkpoint(last, model, opt, device)["epoch"]

    dump_json({"config": asdict(cfg), "n_params": n_params, "train_videos": train_vids, "test_videos": test_vids},
              run_dir / "config.json")
    writer = SummaryWriter(str(run_dir / "tb"))
    t0 = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        total, n = 0.0, 0
        for x, y, mask, _ in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                outs = forward_all(model, x, mask)
            loss = sum(sequence_loss(o, y, mask, cfg.smooth_weight) for o in outs)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            n += 1
        writer.add_scalar("train/loss", total / max(n, 1), epoch + 1)
        if cfg.eval_every and (epoch + 1) % cfg.eval_every == 0 and epoch + 1 < cfg.epochs:
            m = evaluate_model(model, test_ds, num_classes, mapping, device)["summary"]
            for k, v in m.items():
                writer.add_scalar(f"test/{k}", v, epoch + 1)
        save_checkpoint(last, model, opt, epoch + 1, {"config": asdict(cfg)})

    train_time = time.time() - t0
    res = evaluate_model(model, test_ds, num_classes, mapping, device, return_predictions=True)
    for k, v in res["summary"].items():
        writer.add_scalar(f"test/{k}", v, cfg.epochs)
    writer.close()
    preds = res.pop("predictions")
    np.savez_compressed(run_dir / "predictions.npz", **{k: np.stack([p, g_]) for k, (p, g_) in preds.items()})
    res.update(n_params=n_params, train_seconds=train_time, split=cfg.split, config=asdict(cfg))
    dump_json(res, run_dir / "metrics.json")
    return res
