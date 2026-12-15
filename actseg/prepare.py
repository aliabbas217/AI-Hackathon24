"""Extract and sanity-check the public MS-TCN-format GTEA package (features, labels, splits)."""
from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from actseg.data import check_no_leakage, get_split, parse_video_name, read_mapping

REQUIRED = ("features", "groundTruth", "splits", "mapping.txt")


def extract_zip(zip_path: str | Path, out_dir: str | Path) -> Path:
    """Safely extract ``zip_path`` into ``out_dir`` (refuses paths escaping it) and return the dataset root
    (the directory that contains ``features/``)."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            target = (out_dir / PurePosixPath(info.filename)).resolve()
            if out_dir not in target.parents and target != out_dir:
                raise ValueError(f"unsafe path in archive: {info.filename}")
        z.extractall(out_dir)
    return find_root(out_dir)


def find_root(base: str | Path) -> Path:
    base = Path(base)
    for cand in [base, *sorted(p.parent for p in base.rglob("mapping.txt"))]:
        if all((cand / r).exists() for r in REQUIRED):
            return cand
    raise FileNotFoundError(f"no GTEA root (with {REQUIRED}) found under {base}")


def verify_dataset(root: str | Path, n_splits: int = 4) -> dict:
    """Check files, label/feature lengths, and every split for video/subject leakage. Returns a summary."""
    root = Path(root)
    mapping = read_mapping(root / "mapping.txt")
    vids = sorted(p.stem for p in (root / "features").glob("*.npy"))
    if not vids:
        raise FileNotFoundError("no feature files")
    mismatches, dims, lengths = [], set(), []
    for v in vids:
        parse_video_name(v)
        f = np.load(root / "features" / f"{v}.npy", mmap_mode="r")
        n_lab = sum(1 for l in (root / "groundTruth" / f"{v}.txt").read_text().splitlines() if l.strip())
        dims.add(f.shape[0])
        lengths.append(min(f.shape[1], n_lab))
        if f.shape[1] != n_lab:
            mismatches.append((v, f.shape[1], n_lab))
    folds = []
    for s in range(1, n_splits + 1):
        tr, te = get_split(root, s)
        check_no_leakage(tr, te)
        folds.append({"split": s, "train": len(tr), "test": len(te),
                      "test_subjects": sorted({parse_video_name(v)["subject"] for v in te})})
        if set(tr) | set(te) != set(vids):
            raise AssertionError(f"split {s} does not cover all videos exactly once")
    return {"videos": len(vids), "feature_dims": sorted(dims), "classes": mapping,
            "total_frames": int(sum(lengths)), "min_len": min(lengths), "max_len": max(lengths),
            "length_mismatches": mismatches, "folds": folds}
