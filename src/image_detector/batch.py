"""
batch.py — Offline scoring of an image list to CSV

Member: Divisha Manak Bohra (23ESKCA038)

    python -m src.image_detector.batch \\
        --manifest datasets/splits/image_eval_split.csv --role test \\
        --output results/image/scores_test.csv

The manifest needs a ``path`` column (relative to the project root). ``dataset``,
``generator``, ``label`` and ``role`` are copied to the output when present.

``--equalise-format`` re-encodes every image as JPEG (quality 75-95, fixed per path)
before scoring. GenImage stores its real photos as JPEG and its AI images as PNG, so
without this step a detector could score well by recognising the file format alone.
"""

import argparse
import csv
import io
from pathlib import Path
import time
from typing import Dict, List
import zlib

from PIL import Image

from src.image_detector.config import MAX_BATCH_SIZE, PROJECT_ROOT
from src.image_detector.ensemble import ImageEnsembleDetector, MemberLogits
from src.image_detector.preprocessing import decode_image

COPIED = ["dataset", "generator", "label", "role"]
SCORES = ["logit_cnndetection", "logit_grag2021_ldm", "logit_community_forensics"]


def row_logits(row: Dict[str, str]) -> MemberLogits:
    """Member logits of one stored CSV row."""
    return MemberLogits(*(float(row[name]) for name in SCORES))


def equalise_format(image: Image.Image, key: str) -> Image.Image:
    quality = 75 + zlib.crc32(key.encode()) % 21
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def score_rows(
    detector: ImageEnsembleDetector,
    rows: List[Dict[str, str]],
    equalise: bool = False,
    root: Path = PROJECT_ROOT,
) -> List[Dict[str, str]]:
    """Add the member logits to each row. An unreadable image stops the run."""
    images = []
    for r in rows:
        image, _ = decode_image(root / r["path"])
        images.append(equalise_format(image, r["path"]) if equalise else image)
    return [
        {
            **r,
            **{n: f"{v:.5f}" for n, v in zip(SCORES, (s.gan, s.diffusion, s.general))},
        }
        for r, s in zip(rows, detector.score(images))
    ]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--role", help="Keep only rows with this role")
    ap.add_argument("--dataset", help="Keep only rows with this dataset")
    ap.add_argument("--batch-size", type=int, default=MAX_BATCH_SIZE)
    ap.add_argument("--equalise-format", action="store_true")
    ap.add_argument("--logits-only", action="store_true", help="Before tuning exists")
    ap.add_argument("--device")
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for key in ("role", "dataset"):
        wanted = getattr(args, key)
        if wanted:
            rows = [r for r in rows if r.get(key) == wanted]
    if not rows:
        raise SystemExit("No rows match the given filters.")

    config = {"members": {}} if args.logits_only else None
    detector = ImageEnsembleDetector(device=args.device, config=config)
    fields = ["path"] + [c for c in COPIED if c in rows[0]] + SCORES
    if not args.logits_only:
        fields.append("p_ai")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for i in range(0, len(rows), args.batch_size):
            chunk = rows[i : i + args.batch_size]
            for r in score_rows(detector, chunk, args.equalise_format):
                if not args.logits_only:
                    r["p_ai"] = f"{detector.fuse(row_logits(r)).p_ai:.6f}"
                writer.writerow(r)
            done = i + len(chunk)
            if (i // args.batch_size) % 5 == 0 or done == len(rows):
                rate = done / (time.time() - start)
                print(f"{done}/{len(rows)} ({rate:.1f} images/s)", flush=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
