import cv2
import numpy as np
import pytest
import torch

from actseg.backbones import INPUT_HW, PooledBackbone, extract_video, preprocess, read_frames


def _write_video(path, n=5, size=(64, 36)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), 40 * i, dtype=np.uint8))
    w.release()


def test_read_frames_count_and_size(tmp_path):
    p = tmp_path / "v.mp4"
    _write_video(p, n=5)
    frames = list(read_frames(p))
    assert len(frames) == 5 and frames[0].shape == (*INPUT_HW, 3) and frames[0].dtype == np.uint8


def test_preprocess_normalises():
    x = preprocess([np.full((8, 8, 3), 255, np.uint8)], "cpu")
    assert x.shape == (1, 3, 8, 8)
    assert x[0, 0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229, rel=1e-5)


def test_resnet18_pooled_output_shape_without_download():
    m = PooledBackbone("resnet18", pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, *INPUT_HW))
    assert out.shape == (2, 512) == (2, m.out_dim)


def test_extract_video_returns_channels_by_time(tmp_path):
    p = tmp_path / "v.mp4"
    _write_video(p, n=7)
    m = PooledBackbone("resnet18", pretrained=False)
    f = extract_video(m, p, "cpu", batch_size=3)
    assert f.shape == (512, 7) and np.isfinite(f).all()


def test_unknown_backbone():
    with pytest.raises(ValueError):
        PooledBackbone("vgg16")
