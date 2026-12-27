"""
Unit tests for Sprint 3 Week 3 ASVspoof 2019 LA threshold evaluation metrics.

Verifies:
  - Confusion matrix counts, FAR, FRR, HTER, precision, recall, and F1 math
  - Ranking metric math (ROC-AUC, PR-AUC, EER) including tie handling and exact
    parity with scikit-learn when available
  - Generated results/audio/audio_threshold_tuning_metrics.json schema, invariants,
    and EER <= 1.0% Form-2 target satisfaction
"""

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_audio_thresholds import (  # noqa: E402
    compute_calibration_quality,
    compute_confusion_metrics,
    compute_ranking_and_eer,
)


class TestEvaluationMath(unittest.TestCase):
    """Verify exact metric calculations on controlled synthetic fixtures."""

    def test_perfect_separation_metrics(self):
        labels = [1, 1, 0, 0]
        scores = [4.0, 3.0, -2.0, -4.0]
        m = compute_confusion_metrics(labels, scores, threshold=0.0)
        self.assertAlmostEqual(m["far_percent"], 0.0)
        self.assertAlmostEqual(m["frr_percent"], 0.0)
        self.assertAlmostEqual(m["accuracy_percent"], 100.0)
        self.assertEqual(m["confusion_matrix"]["spoof_tp"], 2)
        self.assertEqual(m["confusion_matrix"]["spoof_tn"], 2)
        self.assertEqual(m["confusion_matrix"]["spoof_fp"], 0)
        self.assertEqual(m["confusion_matrix"]["spoof_fn"], 0)

        r = compute_ranking_and_eer(labels, scores)
        self.assertAlmostEqual(r["roc_auc"], 1.0, places=6)
        self.assertAlmostEqual(r["pr_auc_bonafide"], 1.0, places=6)
        self.assertAlmostEqual(r["pr_auc_spoof"], 1.0, places=6)
        self.assertAlmostEqual(r["eer_percent"], 0.0, places=4)

    def test_boundary_equality_counts_as_spoof(self):
        """score == threshold predicts SPOOF (matching ThresholdCalibrator)."""
        labels = [1, 0]
        scores = [1.5, 1.5]
        m = compute_confusion_metrics(labels, scores, threshold=1.5)
        self.assertEqual(m["confusion_matrix"]["spoof_tp"], 1)
        self.assertEqual(m["confusion_matrix"]["spoof_fp"], 1)
        self.assertAlmostEqual(m["frr_percent"], 100.0)
        self.assertAlmostEqual(m["far_percent"], 0.0)

    def test_roc_auc_matches_sklearn_with_ties(self):
        labels = [1, 1, 0, 1, 0, 0, 1, 0]
        scores = [3.1, 2.0, 2.0, 0.5, -0.4, 1.2, 4.0, -2.0]
        r = compute_ranking_and_eer(labels, scores)
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score

            sk_roc = float(roc_auc_score(labels, scores))
            sk_ap_bf = float(average_precision_score(labels, scores))
            sk_ap_sp = float(
                average_precision_score([1 - y for y in labels], [-s for s in scores])
            )
            self.assertAlmostEqual(r["roc_auc"], sk_roc, places=5)
            self.assertAlmostEqual(r["pr_auc_bonafide"], sk_ap_bf, places=5)
            self.assertAlmostEqual(r["pr_auc_spoof"], sk_ap_sp, places=5)
        except ImportError:
            # Pure-Python fallback range check when sklearn is unavailable
            self.assertGreater(r["roc_auc"], 0.8)
            self.assertLessEqual(r["roc_auc"], 1.0)

    def test_calibration_quality_outputs_valid_summary(self):
        labels = [1, 1, 0, 0]
        scores = [5.0, 2.5, -1.0, -5.0]
        q = compute_calibration_quality(labels, scores)
        self.assertGreaterEqual(q["brier_score"], 0.0)
        self.assertLessEqual(q["brier_score"], 1.0)
        self.assertGreaterEqual(q["ece_10_bins"], 0.0)
        self.assertEqual(
            sum(t["count"] for t in q["confidence_tiers"].values()), len(labels)
        )


class TestAsvspoofBenchmarkArtifacts(unittest.TestCase):
    """Validate committed Sprint 3 Week 3 benchmark results on 71,237 samples."""

    def setUp(self):
        self.metrics_path = (
            REPO_ROOT / "results" / "audio" / "audio_threshold_tuning_metrics.json"
        )
        self.assertTrue(
            self.metrics_path.is_file(),
            f"Missing benchmark JSON: {self.metrics_path}",
        )
        self.report = json.loads(self.metrics_path.read_text(encoding="utf-8"))

    def test_sample_counts_and_eer_target_met(self):
        self.assertEqual(self.report["total_samples"], 71237)
        self.assertEqual(
            self.report["bonafide_samples"] + self.report["spoof_samples"], 71237
        )
        self.assertTrue(self.report["target_met"])
        self.assertLessEqual(self.report["verified_eer_percent"], 1.0)
        self.assertAlmostEqual(self.report["verified_eer_percent"], 0.9917, places=3)

    def test_all_profiles_present_and_confusion_totals_match(self):
        for name in ("forensic", "balanced", "high_security"):
            self.assertIn(name, self.report["profiles"])
            cm = self.report["profiles"][name]["confusion_matrix"]
            total = cm["spoof_tp"] + cm["spoof_fp"] + cm["spoof_tn"] + cm["spoof_fn"]
            self.assertEqual(total, 71237)

    def test_profile_tradeoff_ordering_is_strictly_monotone(self):
        p = self.report["profiles"]
        # Higher threshold strictly lowers FAR and increases FRR
        self.assertLess(p["high_security"]["far_percent"], p["balanced"]["far_percent"])
        self.assertLess(p["balanced"]["far_percent"], p["forensic"]["far_percent"])

        self.assertLess(p["forensic"]["frr_percent"], p["balanced"]["frr_percent"])
        self.assertLess(p["balanced"]["frr_percent"], p["high_security"]["frr_percent"])

        # Balanced profile beats uncalibrated argmax on FAR & accuracy
        base = self.report["uncalibrated_softmax_baseline"]
        self.assertLess(p["balanced"]["far_percent"], base["far_percent"])
        self.assertGreater(p["balanced"]["accuracy_percent"], base["accuracy_percent"])

    def test_ranking_metrics_exceed_targets(self):
        rm = self.report["ranking_metrics"]
        self.assertGreater(rm["roc_auc"], 0.999)
        self.assertGreater(rm["pr_auc_spoof"], 0.999)
        self.assertGreater(rm["pr_auc_bonafide"], 0.99)


if __name__ == "__main__":
    unittest.main()
