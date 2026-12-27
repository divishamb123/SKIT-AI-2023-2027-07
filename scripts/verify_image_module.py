"""
verify_image_module.py — Recomputes the image module's published numbers

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

Run from the repository root after the weights and datasets are in place:

    python scripts/verify_image_module.py

It checks facts, not file contents: that the weights are present, that no tuning image is a test
image, that the settings follow from the tuning scores, that evaluation.json follows from
the test scores, that the running service reproduces stored scores for a few test images,
and that the image tests pass.
"""

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_detector.batch import row_logits  # noqa: E402
from src.image_detector.config import (  # noqa: E402
    CNNDETECTION_CHECKPOINT,
    COMMUNITY_FORENSICS_CHECKPOINT,
    GRAG2021_CHECKPOINT,
    load_ensemble_config,
)
from src.image_detector.ensemble import fuse  # noqa: E402
from src.image_detector.service import ImageDetectionService  # noqa: E402

RAW_SCORES = PROJECT_ROOT / "results" / "image" / "scores_test_raw.csv"
TESTS = [
    "tests/test_image_ensemble.py",
    "tests/test_image_results.py",
    "tests/test_image_thresholds.py",
    "tests/test_image_profiles.py",
    "tests/test_image_gateway.py",
    "tests/test_image_queue.py",
]


def check_weights() -> str:
    for path in (
        CNNDETECTION_CHECKPOINT,
        GRAG2021_CHECKPOINT,
        COMMUNITY_FORENSICS_CHECKPOINT,
    ):
        assert path.is_file(), f"missing {path}: run scripts/download_image_weights.py"
    return "all three detector weight files are present"


def check_service_matches_stored_scores(samples: int = 12) -> str:
    """Send real test files through the service and compare with the stored scores."""
    with open(RAW_SCORES, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = rows[:: len(rows) // samples][:samples]
    config, service = load_ensemble_config(), ImageDetectionService()
    worst = 0.0
    for r in rows:
        content = (PROJECT_ROOT / r["path"]).read_bytes()
        live = service.predict(content).probabilities.ai_generated
        worst = max(worst, abs(live - fuse(row_logits(r), config).p_ai))
    assert worst < 0.005, f"largest difference {worst:.4f}"
    return f"{len(rows)} test images, largest difference {worst:.4f}"


def check_tests() -> str:
    """Includes the split-overlap, tuning and evaluation recomputation tests."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *TESTS],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == int(pytest.ExitCode.OK), done.stdout[-2000:]
    return done.stdout.strip().splitlines()[-1]


def main() -> int:
    failed = 0
    for name, check in (
        ("Detector weights", check_weights),
        ("Live service vs stored scores", check_service_matches_stored_scores),
        ("Image tests", check_tests),
    ):
        try:
            print(f"PASS  {name}: {check()}")
        except (AssertionError, OSError) as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    report = json.loads(
        (PROJECT_ROOT / "results" / "image" / "evaluation.json").read_text("utf-8")
    )
    for name, key in (
        ("GenImage", "genimage_equalised"),
        ("OpenFakeTiny", "openfake"),
    ):
        for row in report[key]["per_generator"]:
            print(f"      {name} test, {row['generator']}: AUROC {row['auroc']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
