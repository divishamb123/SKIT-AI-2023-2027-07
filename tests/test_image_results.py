"""
test_image_results.py — Per-generator evaluation and the published numbers

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)
"""

import csv
import json
from pathlib import Path

import pytest

from src.image_detector.config import ENSEMBLE_CONFIG_PATH
from src.image_detector.generalization import evaluate_generators

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT = PROJECT_ROOT / "datasets" / "splits" / "image_eval_split.csv"
RESULTS = PROJECT_ROOT / "results" / "image"


def test_each_generator_is_compared_with_real_photos():
    generators = ["real"] * 4 + ["good"] * 2 + ["bad"] * 2
    scores = [0.1, 0.2, 0.3, 0.6, 0.8, 0.9, 0.0, 0.05]
    table = {
        r.generator: r
        for r in evaluate_generators(["d"] * 8, generators, scores, 0.5, 50)
    }
    assert table["good"].auroc == 1.0
    assert table["good"].detection_rate == 1.0
    assert table["bad"].auroc == 0.0
    assert table["bad"].detection_rate == 0.0
    assert table["good"].false_positive_rate == 0.25
    assert table["all generators"].ai_images == 4


def test_real_images_are_required():
    with pytest.raises(ValueError, match="no real images"):
        evaluate_generators(["d"], ["midjourney"], [0.9], 0.5)


def test_tuning_and_test_images_do_not_overlap():
    roles = {}
    with open(SPLIT, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            assert row["path"] not in roles, "an image is listed twice"
            roles[row["path"]] = row["role"]
    assert set(roles.values()) == {"tune", "test"}


@pytest.mark.parametrize("name", ["genimage_equalised", "openfake"])
def test_published_numbers_can_be_recomputed(name):
    """evaluation.json must follow from the stored test scores and settings."""
    from scripts.evaluate_image_ensemble import TEST_FILES, evaluate
    from scripts.tune_image_ensemble import load_scores

    config = json.loads(ENSEMBLE_CONFIG_PATH.read_text(encoding="utf-8"))
    report = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    filename, dataset = TEST_FILES[name]
    rows = load_scores(RESULTS / filename, role="test", dataset=dataset)
    assert evaluate(rows, config) == report[name]


def test_settings_come_from_the_tuning_scores():
    from scripts.tune_image_ensemble import SCORES, load_scores, tune

    config = json.loads(ENSEMBLE_CONFIG_PATH.read_text(encoding="utf-8"))
    tuned = tune(load_scores(SCORES, role="tune"))
    assert tuned["disagreement_gap"] == config["disagreement_gap"]
    for name, member in tuned["members"].items():
        assert member == pytest.approx(config["members"][name], rel=1e-3)
    assert tuned["fusion"] == pytest.approx(config["fusion"], rel=1e-3)


def test_tuning_refuses_test_rows(tmp_path):
    from scripts.tune_image_ensemble import load_scores

    path = tmp_path / "scores.csv"
    path.write_text(
        "path,dataset,generator,label,role,logit_cnndetection,"
        "logit_grag2021_ldm,logit_community_forensics\n"
        "a.png,genimage,real,0,test,0.0,0.0,0.0\n"
    )
    with pytest.raises(SystemExit):
        load_scores(path, role="tune")
