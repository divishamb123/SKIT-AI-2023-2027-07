"""
Unit tests for AASISTDetector (Week 2 — Docker / degraded-mode behaviour).

These tests verify the detector's graceful-degradation logic without requiring
the actual AASIST-L pretrained weights.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch

_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_AUDIO_SERVICE = os.path.join(_REPO_ROOT, "services", "audio-service")
if _AUDIO_SERVICE not in sys.path:
    sys.path.insert(0, _AUDIO_SERVICE)

# Patch the AASIST Model import so tests do not need the full model architecture
with patch.dict("sys.modules", {"app.models.aasist": MagicMock()}):
    from app.services.audio_detector import AASISTDetector
    from app.services.threshold_calibrator import ThresholdCalibrator, ThresholdMode


class TestAASISTDetectorDegradedMode(unittest.TestCase):
    """Tests for graceful degradation when weights are absent."""

    def setUp(self):
        self.detector = AASISTDetector()

    # ------------------------------------------------------------------
    # is_ready() before load()
    # ------------------------------------------------------------------

    def test_not_ready_before_load(self):
        """Detector must not report ready before load() is called."""
        self.assertFalse(self.detector.is_ready())

    # ------------------------------------------------------------------
    # health() before load()
    # ------------------------------------------------------------------

    def test_health_degraded_before_load(self):
        """health() must return status=degraded before load() is called."""
        info = self.detector.health()
        self.assertEqual(info["status"], "degraded")
        self.assertFalse(info["model_loaded"])

    # ------------------------------------------------------------------
    # load() with missing weight file → still degraded
    # ------------------------------------------------------------------

    def test_load_missing_weights_stays_degraded(self):
        """load() with a non-existent weight path → degraded mode (no crash)."""
        with patch.dict(
            os.environ,
            {
                "AASIST_WEIGHTS_PATH": "/nonexistent/AASIST-L.pth",
                "AASIST_CONFIG_PATH": "/nonexistent/AASIST-L.conf",
            },
        ):
            d = AASISTDetector()
            d.load()  # must NOT raise
            self.assertFalse(d.is_ready())
            info = d.health()
            self.assertEqual(info["status"], "degraded")
            self.assertIn("error", info)

    # ------------------------------------------------------------------
    # predict_sync() in degraded mode → RuntimeError
    # ------------------------------------------------------------------

    def test_predict_sync_raises_when_degraded(self):
        """predict_sync() must raise RuntimeError in degraded mode."""
        dummy_waveform = torch.zeros(1, 64600)
        with self.assertRaises(RuntimeError):
            self.detector.predict_sync(dummy_waveform)

    # ------------------------------------------------------------------
    # health() structure validation
    # ------------------------------------------------------------------

    def test_health_contains_weights_path(self):
        """health() dict must always include weights_path for diagnostics."""
        info = self.detector.health()
        self.assertIn("weights_path", info)


class TestAASISTDetectorHealthyMode(unittest.TestCase):
    """Tests for the happy path when the model loads successfully."""

    def _make_loaded_detector(self) -> AASISTDetector:
        """Return a detector in 'loaded' state using a mock model."""
        detector = AASISTDetector()
        mock_model = MagicMock()
        # AASIST returns (_, logit); logit[0] has shape [2]
        fake_logit = torch.tensor([[2.0, 1.0]])  # spoof=index-0 > bonafide=index-1
        mock_model.return_value = (None, fake_logit)
        detector._model = mock_model
        detector._model_loaded = True
        detector._device = torch.device("cpu")
        return detector

    def test_is_ready_when_loaded(self):
        detector = self._make_loaded_detector()
        self.assertTrue(detector.is_ready())

    def test_health_healthy_when_loaded(self):
        detector = self._make_loaded_detector()
        info = detector.health()
        self.assertEqual(info["status"], "healthy")
        self.assertTrue(info["model_loaded"])

    def test_predict_sync_returns_expected_keys(self):
        detector = self._make_loaded_detector()
        waveform = torch.zeros(1, 64600)
        result = detector.predict_sync(waveform)
        for key in (
            "ai_probability",
            "confidence_score",
            "verdict",
            "processing_time_ms",
            "device_used",
        ):
            self.assertIn(key, result)

    def test_predict_sync_ai_probability_range(self):
        detector = self._make_loaded_detector()
        waveform = torch.zeros(1, 64600)
        result = detector.predict_sync(waveform)
        self.assertGreaterEqual(result["ai_probability"], 0.0)
        self.assertLessEqual(result["ai_probability"], 1.0)

    def test_predict_sync_verdict_is_valid(self):
        detector = self._make_loaded_detector()
        waveform = torch.zeros(1, 64600)
        result = detector.predict_sync(waveform)
        valid_verdicts = {
            "AI_GENERATED",
            "LIKELY_AI",
            "INCONCLUSIVE",
            "LIKELY_HUMAN",
            "HUMAN_GENERATED",
        }
        self.assertIn(result["verdict"], valid_verdicts)


class TestAASISTDetectorThresholdIntegration(unittest.TestCase):
    """Sprint 3 Week 2 tests — ThresholdCalibrator wired into AASISTDetector."""

    def _make_detector_with_logit(
        self, bonafide_logit: float, threshold_mode: str | None = None
    ) -> AASISTDetector:
        detector = AASISTDetector(threshold_mode=threshold_mode)
        mock_model = MagicMock()
        fake_logit = torch.tensor([[-bonafide_logit, bonafide_logit]])
        mock_model.return_value = (None, fake_logit)
        detector._model = mock_model
        detector._model_loaded = True
        detector._device = torch.device("cpu")
        return detector

    def test_default_threshold_mode_is_balanced(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AUDIO_THRESHOLD_MODE", None)
            d = AASISTDetector()
            info = d.threshold_info()
            self.assertEqual(info["mode"], "balanced")
            self.assertAlmostEqual(info["threshold"], 1.7633, places=4)

    def test_env_var_configures_threshold_mode(self):
        with patch.dict(os.environ, {"AUDIO_THRESHOLD_MODE": "high_security"}):
            d = AASISTDetector()
            info = d.threshold_info()
            self.assertEqual(info["mode"], "high_security")
            self.assertAlmostEqual(info["threshold"], 2.4, places=4)

    def test_invalid_env_mode_raises(self):
        with patch.dict(os.environ, {"AUDIO_THRESHOLD_MODE": "unknown_profile"}):
            with self.assertRaises(ValueError):
                AASISTDetector()

    def test_health_exposes_threshold_metadata(self):
        detector = self._make_detector_with_logit(2.0, threshold_mode="forensic")
        health = detector.health()
        self.assertEqual(health["threshold_mode"], "forensic")
        self.assertAlmostEqual(health["decision_threshold"], 0.8, places=4)

    def test_predict_sync_includes_calibration_metadata(self):
        detector = self._make_detector_with_logit(3.0)
        res = detector.predict_sync(torch.zeros(1, 64600))
        for key in (
            "calibrated_verdict",
            "calibrated_probability",
            "confidence_tier",
            "active_mode",
            "active_threshold",
            "raw_score",
        ):
            self.assertIn(key, res)
        self.assertEqual(res["calibrated_verdict"], "bonafide")
        self.assertEqual(res["active_mode"], "balanced")
        self.assertAlmostEqual(res["raw_score"], 3.0, places=5)
        self.assertAlmostEqual(
            res["ai_probability"], 1.0 - res["calibrated_probability"], places=3
        )

    def test_per_request_mode_override_flips_verdict_without_mutation(self):
        # Ambiguous score 1.5 sits above forensic (0.8) and below high_security (2.4)
        detector = self._make_detector_with_logit(1.5, threshold_mode="balanced")
        waveform = torch.zeros(1, 64600)

        res_forensic = detector.predict_sync(waveform, threshold_mode="forensic")
        res_high_sec = detector.predict_sync(waveform, threshold_mode="high_security")

        self.assertEqual(res_forensic["calibrated_verdict"], "bonafide")
        self.assertEqual(res_high_sec["calibrated_verdict"], "spoof")
        self.assertGreater(
            res_high_sec["ai_probability"], res_forensic["ai_probability"]
        )
        # Default detector mode must remain untouched (thread-safe per-call override)
        self.assertEqual(detector.threshold_info()["mode"], "balanced")

    def test_set_threshold_mode_updates_default_profile(self):
        detector = self._make_detector_with_logit(1.5)
        detector.set_threshold_mode(ThresholdMode.FORENSIC)
        res = detector.predict_sync(torch.zeros(1, 64600))
        self.assertEqual(res["active_mode"], "forensic")
        self.assertEqual(res["calibrated_verdict"], "bonafide")

    def test_from_env_and_list_profiles_helpers(self):
        with patch.dict(os.environ, {"AUDIO_THRESHOLD_MODE": "forensic"}):
            cal = ThresholdCalibrator.from_env()
            self.assertEqual(cal.mode, ThresholdMode.FORENSIC)
        profiles = ThresholdCalibrator.list_profiles()
        self.assertEqual(
            set(profiles.keys()), {"balanced", "high_security", "forensic"}
        )


if __name__ == "__main__":
    unittest.main()
