"""Named experiment presets (the baseline + ablation grid reported in docs/report.md)."""
from __future__ import annotations

# name -> Config overrides. Hyper-parameters are the published MS-TCN defaults, fixed before any evaluation.
EXPERIMENTS: dict[str, dict] = {
    # temporal head ablation (both I3D streams)
    "mlp_both": {"model": "mlp", "feature": "both"},  # per-frame baseline: no temporal context
    "tcn_both": {"model": "tcn", "feature": "both"},  # single-stage dilated TCN
    "mstcn_both": {"model": "mstcn", "feature": "both", "model_kwargs": {"stages": 4}},
    "transformer_both": {"model": "transformer", "feature": "both", "lr": 2e-4,
                         "model_kwargs": {"window": 64}},
    # input stream ablation with the same MS-TCN head
    "mstcn_rgb": {"model": "mstcn", "feature": "rgb", "model_kwargs": {"stages": 4}},
    "mstcn_flow": {"model": "mstcn", "feature": "flow", "model_kwargs": {"stages": 4}},
    # same ablation for the no-temporal baseline
    "mlp_rgb": {"model": "mlp", "feature": "rgb"},
    "mlp_flow": {"model": "mlp", "feature": "flow"},
}

DEFAULT_SEEDS = (0, 1, 2)
