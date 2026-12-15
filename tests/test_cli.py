import pytest

import main as cli
from actseg.experiments import EXPERIMENTS


def test_parser_subcommands():
    p = cli.build_parser()
    a = p.parse_args(["train", "--exp", "mstcn_both", "--seeds", "0", "1", "--split", "2"])
    assert a.exp == "mstcn_both" and a.seeds == [0, 1] and a.split == 2
    assert p.parse_args(["extract", "--backbone", "resnet18"]).backbone == ["resnet18"]
    with pytest.raises(SystemExit):
        p.parse_args(["train", "--exp", "x", "--split", "9"])


def test_every_preset_is_a_valid_config():
    from actseg.models import build_model
    from actseg.train import FEATURE_SLICES, Config

    for name, kw in EXPERIMENTS.items():
        cfg = Config(**kw)
        assert cfg.feature in FEATURE_SLICES
        build_model(cfg.model, 16, 11, **cfg.model_kwargs)
