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

OpenFakeTiny (newer generators and Reddit images) is a test set only. Get the two test
files from https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny, revision
9a7f5a7b37490f1b7d557c285eef52b09a90d0c2 (core/test and reddit/test, 1.5 GB), and pass
their folder once with ``--openfake-dir`` to unpack them into datasets/openfake/.
Generators with fewer than 40 images are grouped as ``other``.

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
OPENFAKE = PROJECT_ROOT / "datasets" / "openfake"
OPENFAKE_FILES = {  # name in the repository -> (rows group, SHA-256)
    "core/test-00000-of-00001.parquet": (
        "core",
        "af4d6078f37bc8a270f21f12b23e6eb9c216692dab6692f02f607a0cbb91426b",
    ),
    "reddit/test-00000-of-00001.parquet": (
        "reddit",
        "96f64b123675533bd15be9ba460502d59fa83028c350f9bb1605d0039a7b8cea",
    ),
}
MIN_GENERATOR_IMAGES = 40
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


def unpack_openfake(source: Path) -> None:
    """Write every image to datasets/openfake/<real|ai>_<source or generator>/."""
    import pyarrow.parquet as pq

    for name, (part, expected) in OPENFAKE_FILES.items():
        path = source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {path}")
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(64):
            for row in batch.to_pylist():
                index += 1
                kind = "ai" if row["label"] == "fake" else "real"
                folder = OPENFAKE / f"{kind}_{row['model']}"
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / f"{part}_{index:04d}.img"
                target.write_bytes(row["image"]["bytes"])


def openfake_rows(seen: set[str]) -> List[Dict]:
    """Test rows for the unpacked images, without repeats or images already in ``seen``."""
    seen = set(seen)
    rows: List[Dict] = []
    for path in sorted(OPENFAKE.glob("*/*.img")):
        kind, name = path.parent.name.split("_", 1)
        digest, picture = fingerprint(path)
        if digest in seen or picture in seen:
            continue
        seen.add(digest)
        rows.append(
            {
                "dataset": "openfake",
                "role": "test",
                "label": int(kind == "ai"),
                "generator": name if kind == "ai" else "real",
                "path": path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )
    counts = collections.Counter(r["generator"] for r in rows)
    for r in rows:
        if counts[r["generator"]] < MIN_GENERATOR_IMAGES:
            r["generator"] = "other"
    return rows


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
    return out + genimage + openfake_rows(tune_marks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--openfake-dir",
        type=Path,
        help="Folder with the downloaded OpenFakeTiny files",
    )
    args = parser.parse_args()
    if args.openfake_dir:
        unpack_openfake(args.openfake_dir)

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
