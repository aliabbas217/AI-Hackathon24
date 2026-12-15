import numpy as np
import torch

from actseg.train import Config, run_fold, sequence_loss


def _tiny_root(root):
    for d in ("features", "groundTruth", "splits"):
        (root / d).mkdir(parents=True)
    names = ["background", "take", "open"]
    (root / "mapping.txt").write_text("".join(f"{i} {n}\n" for i, n in enumerate(names)))
    rng = np.random.default_rng(0)
    vids = [f"S{s}_{a}_C1" for s in (1, 2) for a in ("Cheese", "Tea")]
    for v in vids:
        T = 60
        lab = np.repeat([0, 1, 2], 20)
        f = rng.normal(size=(2048, T)).astype(np.float32)
        np.save(root / "features" / f"{v}.npy", f)
        (root / "groundTruth" / f"{v}.txt").write_text("\n".join(names[i] for i in lab) + "\n")
    (root / "splits" / "train.split1.bundle").write_text("".join(f"{v}.txt\n" for v in vids if v.startswith("S2")))
    (root / "splits" / "test.split1.bundle").write_text("".join(f"{v}.txt\n" for v in vids if v.startswith("S1")))


def test_sequence_loss_ignores_padding_and_is_finite():
    logits = torch.randn(2, 3, 10)
    y = torch.randint(0, 3, (2, 10))
    y[1, 6:] = -100
    mask = torch.ones(2, 1, 10)
    mask[1, :, 6:] = 0
    assert torch.isfinite(sequence_loss(logits, y, mask, 0.15))


def test_run_fold_end_to_end_cpu_and_resume(tmp_path):
    root = tmp_path / "gtea"
    _tiny_root(root)
    cfg = Config(data_root=str(root), out_dir=str(tmp_path / "runs"), exp="t", model="tcn", model_kwargs={"layers": 3},
                 epochs=2, eval_every=1, amp=True, split=1)
    res = run_fold(cfg, device="cpu")
    run = tmp_path / "runs" / "t" / "seed0" / "split1"
    assert (run / "metrics.json").exists() and (run / "last.pt").exists() and (run / "predictions.npz").exists()
    assert 0 <= res["summary"]["acc"] <= 100
    cfg.resume = True
    cfg.epochs = 3
    assert run_fold(cfg, device="cpu")["config"]["epochs"] == 3


def test_run_fold_is_seed_deterministic(tmp_path):
    root = tmp_path / "gtea"
    _tiny_root(root)
    kw = dict(data_root=str(root), model="mlp", epochs=3, eval_every=0, split=1, seed=7)
    a = run_fold(Config(out_dir=str(tmp_path / "a"), exp="x", **kw), device="cpu")
    b = run_fold(Config(out_dir=str(tmp_path / "b"), exp="x", **kw), device="cpu")
    assert a["summary"] == b["summary"]
