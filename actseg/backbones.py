"""Frozen per-frame feature extraction with the upstream backbones in ``arch/backbone``.

Each wrapper maps an RGB batch (B, 3, H, W) normalised with ImageNet statistics to a (B, C) vector by
global-average-pooling the last feature map of the upstream backbone. Weights are the ImageNet
checkpoints the upstream code downloads itself; nothing is fine-tuned on GTEA here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
INPUT_HW = (192, 352)  # keeps the 16:9 aspect of the 720x404 videos; divisible-ish by the stride-32 stages


class PooledBackbone(nn.Module):
    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        self.name = name
        if name in ("resnet18", "resnet50"):
            from arch.backbone.resnet import ResNet

            self.net = ResNet(depth=int(name[6:]), variant="d", return_idx=[3], pretrained=pretrained)
            self.out_dim = self.net.out_channels[-1]
        elif name == "dla34":
            from arch.backbone.dla import DLANet

            self.net = DLANet("dla34", pretrained=pretrained, return_index=[3, 3])
            self.out_dim = 512
        elif name == "regnet-y-040":
            from arch.backbone.regnet import RegNet

            self.net = RegNet(name)
            self.out_dim = self.net.model.config.hidden_sizes[-1]
        else:
            raise ValueError(f"unknown backbone {name!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.name == "regnet-y-040":
            fmap = self.net.model(x).last_hidden_state
        else:
            out = self.net(x)
            fmap = out[-1] if isinstance(out, (list, tuple)) else out
        return fmap.mean(dim=(2, 3))


def read_frames(video_path: str | Path, hw=INPUT_HW):
    """Yield RGB uint8 frames (H, W, 3) resized to ``hw`` from a video file."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            frame = cv2.resize(frame, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def preprocess(batch: list[np.ndarray], device: str) -> torch.Tensor:
    x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def extract_video(model: PooledBackbone, video_path: str | Path, device: str, batch_size: int = 64,
                  amp: bool = True) -> np.ndarray:
    """Return features (C, T) float32 for every frame of the video."""
    model.eval()
    feats, buf = [], []

    def flush():
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device == "cuda"):
            f = model(preprocess(buf, device))
        feats.append(f.float().cpu().numpy())
        buf.clear()

    for fr in read_frames(video_path):
        buf.append(fr)
        if len(buf) == batch_size:
            flush()
    if buf:
        flush()
    return np.concatenate(feats).T.astype(np.float32)


def extract_dataset(name: str, root: str | Path, device: str, batch_size: int = 64, limit: int | None = None) -> Path:
    """Extract features for all videos under ``root/Videos`` into ``root/features_<name>/``. Resumable."""
    root = Path(root)
    out = root / f"features_{name}"
    out.mkdir(exist_ok=True)
    model = PooledBackbone(name).to(device)
    videos = sorted((root / "Videos").glob("*.mp4"))[:limit]
    for v in videos:
        target = out / f"{v.stem}.npy"
        if target.exists():
            continue
        f = extract_video(model, v, device, batch_size)
        np.save(target.with_suffix(".tmp.npy"), f)
        target.with_suffix(".tmp.npy").replace(target)
        print(f"{name} {v.stem} {f.shape}", flush=True)
    return out
