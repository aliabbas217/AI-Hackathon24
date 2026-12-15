import pytest
import torch

from actseg.models import MSTCN, build_model, forward_all

B, D, T, C = 2, 32, 50, 11


def _inputs():
    x = torch.randn(B, D, T)
    mask = torch.ones(B, 1, T)
    mask[1, :, 40:] = 0  # second sequence is padded
    return x, mask


@pytest.mark.parametrize("name,kw", [
    ("mlp", {}), ("tcn", {"layers": 4}), ("mstcn", {"stages": 2, "layers": 4}),
    ("transformer", {"layers": 2, "window": 8}),
])
def test_output_shape_finite_and_padding_zeroed(name, kw):
    model = build_model(name, D, C, **kw).eval()
    x, mask = _inputs()
    out = model(x, mask)
    assert out.shape == (B, C, T)
    assert torch.isfinite(out).all()
    assert out[1, :, 40:].abs().sum() == 0


@pytest.mark.parametrize("name,kw", [("tcn", {"layers": 4}), ("transformer", {"layers": 2, "window": 8})])
def test_padding_does_not_change_valid_outputs(name, kw):
    torch.manual_seed(0)
    model = build_model(name, D, C, **kw).eval()
    x, mask = _inputs()
    with torch.no_grad():
        full = model(x[1:, :, :40], mask[1:, :, :40])
        padded = model(x[1:], mask[1:])[:, :, :40]
    assert torch.allclose(full, padded, atol=1e-4)


def test_mstcn_all_stages_and_gradients():
    model = MSTCN(D, C, stages=3, layers=3)
    x, mask = _inputs()
    outs = forward_all(model, x, mask)
    assert len(outs) == 3
    sum(o.mean() for o in outs).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("nope", D, C)


def test_transformer_attention_mask_window_padding_and_diagonal():
    from actseg.models import TransformerSeg

    m = TransformerSeg(D, C, d_model=16, heads=2, layers=1, window=2)
    mask = torch.ones(1, 1, 8)
    mask[0, :, 6:] = 0
    blocked = m._attn_mask(mask)[0]  # (T, T) for head 0
    assert blocked.shape == (8, 8)
    assert not blocked.diagonal().any()  # a position can always attend to itself (no all-masked rows)
    assert blocked[0, 5].item() is True  # outside the +/-2 window
    assert blocked[3, 6].item() is True  # padded key
    assert blocked[3, 4].item() is False
