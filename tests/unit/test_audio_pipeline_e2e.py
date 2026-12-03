"""
Automated pytest wrapper for the cross-service Audio E2E Pipeline verification.

Exercises: 2-second 16 kHz PCM .wav -> POST /api/v1/detect/audio?threshold_mode=high_security
-> real JSON queue serialization -> QueueConsumer._process_message -> ThresholdCalibrator
(high_security) -> GET /api/v1/jobs/{job_id} == completed.
"""

import sys
from pathlib import Path

E2E_DIR = Path(__file__).resolve().parent.parent / "e2e"
if str(E2E_DIR) not in sys.path:
    sys.path.insert(0, str(E2E_DIR))

from verify_audio_pipeline import run_in_process_e2e  # noqa: E402


def test_audio_pipeline_e2e_high_security():
    summary = run_in_process_e2e()
    assert summary["routing_key"] == "forensics.audio.detect"
    assert summary["final_status"] == "completed"
    assert summary["active_mode"] == "high_security"
    assert abs(summary["active_threshold"] - 2.4) < 1e-6
    assert summary["calibrated_verdict"] == "spoof"
    assert 0.0 <= summary["ai_probability"] <= 1.0
