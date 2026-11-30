"""
test_sprint3_week4_integration.py — Integration Test Suite for Sprint 3 Week 4

Validates the full end-to-end integration of:
1. Multi-model ensemble (ResNet-18 + MobileNetV3-Small) in ImageDetectionService
2. Temperature scaling probability calibration (T* = 0.550)
3. Dynamic operational threshold profiles (balanced, high_precision, high_recall, max_f1, youden_j)
4. GET /api/detect/image/profiles endpoint
5. Single and batched API routes with query-level thresholding and profile selection
6. Margin distance calculation and confidence tier classification
"""

import base64
import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image
import numpy as np

from src.image_detector.api import create_app
from src.image_detector.config import (
    DEFAULT_OPERATING_THRESHOLD,
    DEFAULT_PROFILE,
    MODEL_VERSION_ENSEMBLE,
    OPTIMIZED_TEMPERATURE,
)
from src.image_detector.schemas import (
    CalibrationMetadata,
    EnsembleMetadata,
    PredictionVerdict,
)
from src.image_detector.service import ImageDetectionService


@pytest.fixture
def sample_pil_image() -> Image.Image:
    """Creates a deterministic RGB image for test inference."""
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:, :, 0] = 120
    arr[:, :, 1] = 180
    arr[:, :, 2] = 220
    return Image.fromarray(arr)


@pytest.fixture
def sample_png_bytes(sample_pil_image: Image.Image) -> bytes:
    """Encodes sample image into PNG binary bytes."""
    buf = io.BytesIO()
    sample_pil_image.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def sample_base64_data(sample_png_bytes: bytes) -> str:
    """Encodes sample image into Base64 RFC 2397 Data URI."""
    b64 = base64.b64encode(sample_png_bytes).decode("utf-8")
    return f"data:image/png;base64,{b64}"


@pytest.fixture
def test_client() -> TestClient:
    """Instantiates a FastAPI TestClient."""
    app = create_app()
    return TestClient(app)


# --------------------------------------------------------------------------
# 1. ImageDetectionService Integration Tests
# --------------------------------------------------------------------------
def test_service_initialization_ensemble_discovery():
    """Verify service auto-activates ensemble mode and reports correct model version."""
    service = ImageDetectionService(enable_ensemble=True)
    assert service.is_ensemble is True
    assert service.model_version == MODEL_VERSION_ENSEMBLE
    assert service.temperature == pytest.approx(OPTIMIZED_TEMPERATURE, abs=0.01)


def test_service_predict_returns_calibration_and_ensemble_metadata(sample_png_bytes):
    """Verify predict output contains rich calibration and ensemble metadata."""
    service = ImageDetectionService(enable_ensemble=True)
    resp = service.predict(sample_png_bytes, filename="test.png")

    assert resp.calibration is not None
    assert isinstance(resp.calibration, CalibrationMetadata)
    assert resp.calibration.calibrated is True
    assert resp.calibration.temperature == pytest.approx(
        OPTIMIZED_TEMPERATURE, abs=0.001
    )
    assert resp.calibration.profile == DEFAULT_PROFILE
    assert resp.calibration.operating_threshold == pytest.approx(
        DEFAULT_OPERATING_THRESHOLD, abs=0.001
    )
    assert resp.calibration.confidence_tier in {"HIGH", "MEDIUM", "LOW"}
    assert resp.calibration.margin_distance >= 0.0

    assert resp.ensemble_metadata is not None
    assert isinstance(resp.ensemble_metadata, EnsembleMetadata)
    assert resp.ensemble_metadata.ensemble_strategy == "weighted_soft_voting"
    assert len(resp.ensemble_metadata.submodels) == 2
    model_names = {sm.model_name for sm in resp.ensemble_metadata.submodels}
    assert "resnet18" in model_names
    assert "mobilenet_v3" in model_names
    assert 0.0 <= resp.ensemble_metadata.consensus_score <= 1.0


def test_service_profile_high_precision(sample_png_bytes):
    """Verify selecting high_precision profile configures operating threshold tau* = 0.8500."""
    service = ImageDetectionService(enable_ensemble=True)
    resp = service.predict(sample_png_bytes, profile="high_precision")

    assert resp.calibration.profile == "high_precision"
    assert resp.calibration.operating_threshold == pytest.approx(0.8500, abs=0.001)


def test_service_profile_high_recall(sample_png_bytes):
    """Verify selecting high_recall profile configures operating threshold tau* = 0.1500."""
    service = ImageDetectionService(enable_ensemble=True)
    resp = service.predict(sample_png_bytes, profile="high_recall")

    assert resp.calibration.profile == "high_recall"
    assert resp.calibration.operating_threshold == pytest.approx(0.1500, abs=0.001)


def test_service_custom_threshold_override(sample_png_bytes):
    """Verify supplying custom threshold overrides profile and sets profile='custom'."""
    service = ImageDetectionService(enable_ensemble=True)
    resp = service.predict(sample_png_bytes, threshold=0.7350)

    assert resp.calibration.profile == "custom"
    assert resp.calibration.operating_threshold == pytest.approx(0.7350, abs=0.001)


def test_service_probability_axioms_preserved(sample_png_bytes):
    """Verify probabilities sum to 1.0 within numerical precision."""
    service = ImageDetectionService(enable_ensemble=True)
    resp = service.predict(sample_png_bytes)

    prob_sum = resp.probabilities.real + resp.probabilities.ai_generated
    assert pytest.approx(prob_sum, abs=1e-3) == 1.0


def test_service_fallback_when_ensemble_disabled(sample_png_bytes):
    """Verify service gracefully falls back to baseline model when enable_ensemble=False."""
    service = ImageDetectionService(enable_ensemble=False)
    assert service.is_ensemble is False
    resp = service.predict(sample_png_bytes)

    assert resp.ensemble_metadata is None
    assert resp.calibration is not None
    assert resp.verdict in {PredictionVerdict.REAL, PredictionVerdict.AI_GENERATED}


# --------------------------------------------------------------------------
# 2. Batch Processing with Thresholding Tests
# --------------------------------------------------------------------------
def test_service_predict_batch_with_profile(sample_png_bytes):
    """Verify batch inference applies dynamic threshold profiles to every batch item."""
    service = ImageDetectionService(enable_ensemble=True)
    batch = [sample_png_bytes, sample_png_bytes]
    batch_resp = service.predict_batch(batch, profile="high_precision")

    assert batch_resp.summary.successful_count == 2
    assert batch_resp.summary.failed_count == 0
    assert batch_resp.model_version == MODEL_VERSION_ENSEMBLE
    for res in batch_resp.results:
        assert res.calibration.profile == "high_precision"
        assert res.calibration.operating_threshold == pytest.approx(0.8500, abs=0.001)


# --------------------------------------------------------------------------
# 3. REST API Endpoint Integration Tests
# --------------------------------------------------------------------------
def test_api_get_threshold_profiles(test_client: TestClient):
    """Verify GET /api/detect/image/profiles returns all 5 calibrated operational profiles."""
    resp = test_client.get("/api/detect/image/profiles")
    assert resp.status_code == 200
    data = resp.json()

    assert data["default_profile"] == "balanced"
    assert data["optimal_temperature"] == pytest.approx(
        OPTIMIZED_TEMPERATURE, abs=0.001
    )
    profiles = data["profiles"]
    expected_keys = {"balanced", "high_precision", "high_recall", "max_f1", "youden_j"}
    assert expected_keys.issubset(set(profiles.keys()))

    for key in expected_keys:
        p = profiles[key]
        assert "profile_name" in p
        assert "optimal_threshold" in p
        assert "expected_fpr" in p
        assert "expected_fnr" in p
        assert 0.0 < p["optimal_threshold"] < 1.0


def test_api_detect_image_with_profile_param(
    test_client: TestClient, sample_png_bytes: bytes
):
    """Verify POST /api/detect/image accepts ?profile=high_recall and returns telemetry."""
    files = {"file": ("scan.png", sample_png_bytes, "image/png")}
    resp = test_client.post("/api/detect/image?profile=high_recall", files=files)

    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] in ["REAL", "AI_GENERATED"]
    assert data["calibration"]["profile"] == "high_recall"
    assert data["calibration"]["operating_threshold"] == pytest.approx(
        0.1500, abs=0.001
    )
    assert data["ensemble_metadata"] is not None
    assert len(data["ensemble_metadata"]["submodels"]) == 2


def test_api_detect_image_with_custom_threshold_param(
    test_client: TestClient, sample_png_bytes: bytes
):
    """Verify POST /api/detect/image accepts ?threshold=0.82 custom parameter."""
    files = {"file": ("scan.png", sample_png_bytes, "image/png")}
    resp = test_client.post("/api/detect/image?threshold=0.82", files=files)

    assert resp.status_code == 200
    data = resp.json()
    assert data["calibration"]["profile"] == "custom"
    assert data["calibration"]["operating_threshold"] == pytest.approx(
        0.8200, abs=0.001
    )


def test_api_detect_image_base64_with_profile(
    test_client: TestClient, sample_base64_data: str
):
    """Verify POST /api/detect/image/base64 accepts profile parameter."""
    payload = {"image_data": sample_base64_data, "filename": "b64_test.png"}
    resp = test_client.post("/api/detect/image/base64?profile=balanced", json=payload)

    assert resp.status_code == 200
    data = resp.json()
    assert data["calibration"]["profile"] == "balanced"
    assert data["calibration"]["operating_threshold"] == pytest.approx(
        0.4700, abs=0.001
    )
    assert "margin_distance" in data["calibration"]
    assert "confidence_tier" in data["calibration"]
