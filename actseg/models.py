"""Frame-feature -> per-frame action logits models.

All models take ``x`` of shape (B, D, T) (pre-extracted frame features, channel first, as in the
upstream ``dataloader/action_dataloader.py``) and a ``mask`` (B, 1, T) of valid frames, and
return logits of shape (B, num_classes, T).  ``MSTCN`` and ``TransformerSeg`` can return the
logits of every stage for deep supervision.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameMLP(nn.Module):
    """No temporal context: each frame is classified independently (1x1 convs)."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 256, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden, 1), nn.ReLU(), nn.Dropout(dropout), nn.Conv1d(hidden, num_classes, 1)
        )

    def forward(self, x, mask=None):
        out = self.net(x)
        return out * mask if mask is not None else out


class DilatedResidualLayer(nn.Module):
    def __init__(self, dilation: int, channels: int, dropout: float = 0.5):
        super().__init__()
        self.conv_dilated = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv_1x1 = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        out = self.conv_1x1(F.relu(self.conv_dilated(x)))
        out = self.dropout(out)
        return (x + out) * mask


class SingleStageTCN(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, channels: int = 64, layers: int = 10, dropout: float = 0.5):
        super().__init__()
        self.conv_in = nn.Conv1d(in_dim, channels, 1)
        self.layers = nn.ModuleList(
            [DilatedResidualLayer(2**i, channels, dropout) for i in range(layers)]
        )
        self.conv_out = nn.Conv1d(channels, num_classes, 1)

    def forward(self, x, mask):
        out = self.conv_in(x) * mask
        for layer in self.layers:
            out = layer(out, mask)
        return self.conv_out(out) * mask


class MSTCN(nn.Module):
    """Multi-stage TCN (Farha & Gall 2019): stage 1 on features, later stages refine softmax output."""

    def __init__(self, in_dim: int, num_classes: int, stages: int = 4, channels: int = 64, layers: int = 10,
                 dropout: float = 0.5):
        super().__init__()
        self.stage1 = SingleStageTCN(in_dim, num_classes, channels, layers, dropout)
        self.stages = nn.ModuleList(
            [SingleStageTCN(num_classes, num_classes, channels, layers, dropout) for _ in range(stages - 1)]
        )

    def forward(self, x, mask, all_stages: bool = False):
        out = self.stage1(x, mask)
        outs = [out]
        for s in self.stages:
            out = s(F.softmax(out, dim=1) * mask, mask)
            outs.append(out)
        return outs if all_stages else outs[-1]


class _PosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 8192):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):  # x: (B, T, C)
        return x + self.pe[: x.size(1)]


class TransformerSeg(nn.Module):
    """Small Transformer encoder with a local attention window, followed by a 1x1 classifier."""

    def __init__(self, in_dim: int, num_classes: int, d_model: int = 128, heads: int = 4, layers: int = 4,
                 window: int = 64, dropout: float = 0.3):
        super().__init__()
        self.window = window
        self.heads = heads
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Conv1d(in_dim, d_model, 1))
        self.pos = _PosEnc(d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Conv1d(d_model, num_classes, 1)

    def _attn_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """(B*heads, T, T) bool, True = blocked. Blocks padded keys and keys outside the window;
        the diagonal is always open so padded query rows never become all-masked (NaN)."""
        B, _, T = mask.shape
        idx = torch.arange(T, device=mask.device)
        blocked = (mask.squeeze(1) == 0)[:, None, :].expand(B, T, T).clone()
        if self.window > 0:
            blocked |= ((idx[None, :] - idx[:, None]).abs() > self.window)[None]
        blocked[:, idx, idx] = False
        return blocked.repeat_interleave(self.heads, dim=0)

    def forward(self, x, mask):
        h = self.proj(x).transpose(1, 2)  # (B, T, C)
        h = self.pos(h)
        h = self.encoder(h, mask=self._attn_mask(mask))
        return self.head(h.transpose(1, 2)) * mask


def build_model(name: str, in_dim: int, num_classes: int, **kw) -> nn.Module:
    if name == "mlp":
        return FrameMLP(in_dim, num_classes, **kw)
    if name == "tcn":
        return SingleStageTCN(in_dim, num_classes, **kw)
    if name == "mstcn":
        return MSTCN(in_dim, num_classes, **kw)
    if name == "transformer":
        return TransformerSeg(in_dim, num_classes, **kw)
    raise ValueError(f"unknown model {name!r}")


def forward_all(model: nn.Module, x, mask) -> list[torch.Tensor]:
    """Logits of every stage (single-element list for single-stage models)."""
    if isinstance(model, MSTCN):
        return model(x, mask, all_stages=True)
    return [model(x, mask)]
