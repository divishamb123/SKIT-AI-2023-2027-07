"""
check_image_size_effect.py — Is BigGAN detected for its content or for its size?

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

GenImage's BigGAN images are 128x128 while its real photos are larger. This check shrinks
400 real test photos to 128x128 and compares BigGAN with them, so size is the same on both
sides. No setting is changed by the result.

Output: results/image/size_check.json
"""

import csv
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detector.batch import equalise_format  # noqa: E402
from src.image_detector.config import load_ensemble_config  # noqa: E402
from src.image_detector.ensemble import ImageEnsembleDetector  # noqa: E402
from src.image_detector.preprocessing import decode_image  # noqa: E402

SPLIT = PROJECT_ROOT / "datasets" / "splits" / "image_eval_split.csv"
OUTPUT = PROJECT_ROOT / "results" / "image" / "size_check.json"
SIZE = 128


def main() -> None:
    with open(SPLIT, encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["role"] == "test" and r["dataset"] == "genimage"
        ]
    fake = [r for r in rows if r["generator"] == "biggan"]
    real = random.Random(0).sample([r for r in rows if r["label"] == "0"], len(fake))
    detector = ImageEnsembleDetector()
    tau = load_ensemble_config()["profiles"]["balanced"]["threshold"]

    def scores(group, shrink):
        out = []
        for i in range(0, len(group), 16):
            images = []
            for r in group[i : i + 16]:
                image, _ = decode_image(PROJECT_ROOT / r["path"])
                if shrink:
                    image = ImageOps.fit(image, (SIZE, SIZE), Image.LANCZOS)
                images.append(equalise_format(image, r["path"]))
            out += [(s.gan, detector.fuse(s).p_ai) for s in detector.score(images)]
        return out

    ai, original, shrunk = scores(fake, False), scores(real, False), scores(real, True)
    labels = [1] * len(ai) + [0] * len(ai)

    def auroc(photos, k):
        values = [s[k] for s in ai] + [s[k] for s in photos]
        return round(float(roc_auc_score(labels, values)), 4)

    report = {
        "biggan_images": len(ai),
        "real_photos": len(real),
        "biggan_vs_original_photos": {
            "cnndetection_auroc": auroc(original, 0),
            "ensemble_auroc": auroc(original, 1),
        },
        "biggan_vs_photos_shrunk_to_128": {
            "cnndetection_auroc": auroc(shrunk, 0),
            "ensemble_auroc": auroc(shrunk, 1),
        },
        "real_photos_flagged_balanced": {
            "original": round(sum(s[1] >= tau for s in original) / len(original), 4),
            "shrunk_to_128": round(sum(s[1] >= tau for s in shrunk) / len(shrunk), 4),
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
