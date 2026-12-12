"""
test_threshold_tuning.py — Threshold selection on scores with known answers

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

The scores below are made up so that the correct threshold is known in advance. They
test the selection code and say nothing about detector accuracy.
"""

import numpy as np
import pytest

from src.image_detector.threshold_tuner import ThresholdMode, ThresholdTuner

# 100 real images score 0.00-0.99 evenly; 100 AI images score 0.50-0.995 evenly.
REAL = np.arange(100) / 100.0
FAKE = 0.5 + np.arange(100) / 200.0
LABELS = [0] * 100 + [1] * 100
SCORES = np.r_[REAL, FAKE]


@pytest.fixture(scope="module")
def sweep():
    return ThresholdTuner.sweep_thresholds(LABELS, SCORES)


def test_sweep_counts(sweep):
    assert len(sweep) == 99
    at_half = next(p for p in sweep if p.threshold == 0.5)
    assert (at_half.tp, at_half.fp, at_half.tn, at_half.fn) == (100, 50, 50, 0)
    assert at_half.precision == pytest.approx(2 / 3, abs=1e-4)
    assert at_half.youden_j == 0.5


def test_higher_threshold_flags_fewer_images(sweep):
    flagged = [p.tp + p.fp for p in sweep]
    assert flagged == sorted(flagged, reverse=True)


def test_profiles_meet_their_objectives(sweep):
    tuned = ThresholdTuner().tune_all_profiles(sweep)
    balanced = tuned["balanced"].metrics
    assert abs(balanced.fpr - balanced.fnr) == min(abs(p.fpr - p.fnr) for p in sweep)
    assert tuned["high_precision_ai"].metrics.fpr <= ThresholdTuner.TARGET_FPR
    assert tuned["high_recall_ai"].metrics.recall >= ThresholdTuner.TARGET_RECALL
    assert tuned["max_f1"].metrics.f1_score == max(p.f1_score for p in sweep)
    assert tuned["youden_j"].metrics.youden_j == max(p.youden_j for p in sweep)


def test_invalid_input():
    assert ThresholdTuner.sweep_thresholds([], []) == []
    with pytest.raises(ValueError, match="Length mismatch"):
        ThresholdTuner.sweep_thresholds([0, 1], [0.5])
    with pytest.raises(ValueError):
        ThresholdTuner.find_optimal_threshold([], ThresholdMode.BALANCED)


def test_generators_count_equally_when_choosing_thresholds():
    from scripts.tune_image_ensemble import equal_weight_indices

    names = ["real"] * 6 + ["many"] * 4 + ["few"] * 2
    picked = [names[i] for i in equal_weight_indices([{"generator": n} for n in names])]
    assert picked.count("many") == picked.count("few")
    assert picked.count("real") == picked.count("many") + picked.count("few")
