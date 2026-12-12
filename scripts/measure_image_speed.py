"""
measure_image_speed.py — Time per image for the baseline and the ensemble

Member: Divisha Manak Bohra (23ESKCA038)

Sends 32 GenImage tuning images through the service one by one and as one batch, and
stores the mean time per image of the median round. Close other heavy programs first.

Output: results/image/speed.json
"""

import csv
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detector.service import ImageDetectionService  # noqa: E402

SPLIT = PROJECT_ROOT / "datasets" / "splits" / "image_eval_split.csv"
OUTPUT = PROJECT_ROOT / "results" / "image" / "speed.json"
IMAGES, ROUNDS = 32, 3


def measure(service: ImageDetectionService, data: list) -> dict:
    service.predict(data[0])  # warm-up, not timed
    service.predict_batch(data[:8])
    single, batch, slowest = [], [], 0.0
    for _ in range(ROUNDS):
        times = []
        for image in data:
            start = time.perf_counter()
            service.predict(image)
            times.append(time.perf_counter() - start)
        single.append(statistics.mean(times))
        slowest = max(slowest, *times)
        start = time.perf_counter()
        result = service.predict_batch(data)
        batch.append((time.perf_counter() - start) / len(data))
        assert result.summary.successful_count == len(data)
    return {
        "single_ms_per_image": round(statistics.median(single) * 1000, 1),
        "single_ms_slowest": round(slowest * 1000, 1),
        "batch_ms_per_image": round(statistics.median(batch) * 1000, 1),
    }


def main() -> None:
    with open(SPLIT, encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["role"] == "tune" and r["dataset"] == "genimage"
        ]
    rows = rows[:: len(rows) // IMAGES][:IMAGES]
    data = [(PROJECT_ROOT / r["path"]).read_bytes() for r in rows]
    gpu = "mps" if torch.backends.mps.is_available() else "cpu"
    report = {"machine": platform.platform(), "images": IMAGES, "rounds": ROUNDS}
    for name, options in (
        (f"baseline_{gpu}", {"enable_ensemble": False, "device": gpu}),
        (f"ensemble_{gpu}", {"device": gpu}),
        ("ensemble_cpu", {"device": "cpu"}),
    ):
        report[name] = measure(ImageDetectionService(**options), data)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
