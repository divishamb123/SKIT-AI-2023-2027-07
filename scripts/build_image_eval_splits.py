"""
build_image_eval_splits.py — Leak-free tuning / test split for the image ensemble

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

The manifest's 12,000-image GenImage `holdout` is the only high-resolution data in
the project, so the ensemble cannot be tuned on it *and* tested on it. This script
divides it once, deterministically:

    tune : 20 % of every generator — ensemble weight, temperature, thresholds
    test : 80 % of every generator — scored once with the frozen configuration

The CIFAKE `val` and `test` partitions are passed through unchanged as a
low-resolution sanity check (CIFAKE images are only 32x32 pixels).

Images are assigned by a hash of their path, so the split never depends on file
order. Exact and near duplicates (64-bit difference hash) that would straddle the two
GenImage partitions are moved to `tune`, which keeps `test` clean.

Output: datasets/splits/image_eval_split.csv
"""

import argparse
import collections
import csv
import hashlib
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT_ROOT / "datasets" / "splits" / "manifest.csv"
OUTPUT = PROJECT_ROOT / "datasets" / "splits" / "image_eval_split.csv"
TUNE_FRACTION = 0.20
SEED = "sprint3-image-eval-v1"


def path_rank(path: str) -> str:
    """Stable pseudo-random ordering key that does not depend on directory order."""
    return hashlib.sha256(f"{SEED}:{path}".encode()).hexdigest()


def fingerprint(path: Path) -> tuple[str, str]:
    """Return (SHA-256 of the file, 64-bit difference hash of the picture)."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as img:
        small = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=int)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return digest, np.packbits(bits).tobytes().hex()


def build(manifest: Path = MANIFEST, root: Path = PROJECT_ROOT) -> List[Dict]:
    with open(manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out: List[Dict] = []
    for r in rows:
        if r["dataset"] == "cifake" and r["split"] in {"val", "test"}:
            out.append({**r, "role": "tune" if r["split"] == "val" else "test"})

    by_gen = collections.defaultdict(list)
    for r in rows:
        if r["dataset"] == "genimage":
            by_gen[r["generator"]].append(r)

    genimage: List[Dict] = []
    for gen in sorted(by_gen):
        items = sorted(by_gen[gen], key=lambda r: path_rank(r["path"]))
        cut = round(len(items) * TUNE_FRACTION)
        for i, r in enumerate(items):
            genimage.append({**r, "role": "tune" if i < cut else "test"})

    tune_marks: set[str] = set()
    for r in genimage:
        r["_marks"] = fingerprint(root / r["path"])
        if r["role"] == "tune":
            tune_marks.update(r["_marks"])
    moved = 0
    for r in genimage:
        if r["role"] == "test" and tune_marks.intersection(r["_marks"]):
            r["role"] = "tune"
            moved += 1
        del r["_marks"]
    print(f"Duplicates of tuning images moved out of the test partition: {moved}")
    return out + genimage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    rows = build()
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["dataset", "role", "label", "generator", "path"]
        )
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})

    counts = collections.Counter(
        (r["dataset"], r["role"], r["generator"]) for r in rows
    )
    for key, n in sorted(counts.items()):
        print(*key, n)
    print(f"Wrote {len(rows):,} rows to {args.output}")


if __name__ == "__main__":
    main()
