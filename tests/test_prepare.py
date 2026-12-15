import zipfile

import numpy as np
import pytest

from actseg.prepare import extract_zip, find_root, verify_dataset


def _make_dataset(root):
    for d in ("features", "groundTruth", "splits"):
        (root / d).mkdir(parents=True)
    (root / "mapping.txt").write_text("0 background\n1 take\n")
    vids = {"S1_Cheese_C1": 6, "S2_Cheese_C1": 7}
    for v, n in vids.items():
        np.save(root / "features" / f"{v}.npy", np.zeros((4, n), dtype=np.float32))
        (root / "groundTruth" / f"{v}.txt").write_text("\n".join(["background"] * 3 + ["take"] * (n - 3)) + "\n")
    for s, (tr, te) in enumerate([("S2_Cheese_C1", "S1_Cheese_C1"), ("S1_Cheese_C1", "S2_Cheese_C1")], 1):
        (root / "splits" / f"train.split{s}.bundle").write_text(f"{tr}.txt\n")
        (root / "splits" / f"test.split{s}.bundle").write_text(f"{te}.txt\n")


def test_verify_dataset_ok(tmp_path):
    _make_dataset(tmp_path)
    s = verify_dataset(tmp_path, n_splits=2)
    assert s["videos"] == 2 and s["feature_dims"] == [4] and s["total_frames"] == 13
    assert s["folds"][0]["test_subjects"] == [1]


def test_verify_dataset_detects_leaky_split(tmp_path):
    _make_dataset(tmp_path)
    (tmp_path / "splits" / "train.split1.bundle").write_text("S1_Cheese_C1.txt\n")
    with pytest.raises(AssertionError):
        verify_dataset(tmp_path, n_splits=2)


def test_extract_zip_and_find_root(tmp_path):
    src = tmp_path / "src" / "gtea"
    _make_dataset(src)
    zpath = tmp_path / "gtea.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for p in src.rglob("*"):
            if p.is_file():
                z.write(p, "gtea/" + p.relative_to(src).as_posix())
    root = extract_zip(zpath, tmp_path / "out")
    assert root == find_root(tmp_path / "out") and (root / "mapping.txt").exists()


def test_extract_zip_rejects_path_traversal(tmp_path):
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(ValueError, match="unsafe"):
        extract_zip(zpath, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()
