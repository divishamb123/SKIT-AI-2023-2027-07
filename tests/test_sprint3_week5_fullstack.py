"""
test_sprint3_week5_fullstack.py — Full-Stack Integration Test Suite for Sprint 3 Week 5

Member: Divisha Manak Bohra (23ESKCA038)
Role: Member 1 — Image Detection Modality & Image Interface
Milestone: Sprint 3 (Accuracy Optimisation) — Week 5

Validates end-to-end full-stack integration across:
1. Batch inference returning per-item EnsembleMetadata & CalibrationMetadata
2. API Gateway proxy routes (/image/profiles, /image/direct, /image/direct-batch, /image/direct-base64)
   forwarding calibrated threshold & profile query parameters
3. Async stub-consumer telemetry persistence & forwarding
4. Docker Compose checkpoint volume mounting for fine-tuned vision weights
5. Frontend TypeScript contracts, EnsembleCalibrationCard, DecisionBoundaryController,
   ForensicReportModal, and /image-detection page integration
"""

import io
import os
from pathlib import Path
import sys
import types
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, status
from fastapi.testclient import TestClient
import httpx
import numpy as np
from PIL import Image
import pytest

from src.image_detector.config import (
    DEFAULT_OPERATING_THRESHOLD,
    MODEL_VERSION_ENSEMBLE,
)
from src.image_detector.schemas import EnsembleMetadata
from src.image_detector.service import ImageDetectionService

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
GATEWAY_DIR = PROJECT_ROOT / "services" / "api-gateway"
CONSUMER_PATH = PROJECT_ROOT / "services" / "stub-consumer" / "main.py"
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"


@pytest.fixture
def sample_png_bytes() -> bytes:
    """Create deterministic PNG bytes for batch and gateway testing."""
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:, :, 0] = 90
    arr[:, :, 1] = 160
    arr[:, :, 2] = 210
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def gateway_client():
    """Initialize FastAPI TestClient wrapping the real API Gateway detect router."""
    os.environ.setdefault("JWT_SECRET_KEY", "test_secret_key")
    os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
    os.environ.setdefault("MINIO_SECRET_KEY", "test_minio_secret")
    os.environ.setdefault("IMAGE_SERVICE_URL", "http://mock-image-service:8004")

    saved_modules = dict(sys.modules)
    added_path = False
    if str(GATEWAY_DIR) not in sys.path:
        sys.path.insert(0, str(GATEWAY_DIR))
        added_path = True

    for mod in list(sys.modules.keys()):
        if mod == "app" or mod.startswith("app."):
            del sys.modules[mod]

    # Provide lightweight stubs only for container-only infra libs if absent locally
    for stub_name in ("slowapi", "slowapi.util", "minio", "minio.error", "aio_pika"):
        if stub_name not in sys.modules:
            try:
                __import__(stub_name)
            except ImportError:
                stub = types.ModuleType(stub_name)
                if stub_name in ("slowapi", "minio"):
                    stub.__path__ = []
                if stub_name == "slowapi":

                    class _NoopLimiter:
                        def __init__(self, *args, **kwargs):
                            pass

                        def limit(self, *args, **kwargs):
                            return lambda fn: fn

                    stub.Limiter = _NoopLimiter
                elif stub_name == "slowapi.util":
                    stub.get_remote_address = lambda *args, **kwargs: "127.0.0.1"
                elif stub_name == "minio":
                    stub.Minio = lambda *args, **kwargs: None
                elif stub_name == "minio.error":
                    stub.S3Error = Exception
                elif stub_name == "aio_pika":
                    stub.connect_robust = AsyncMock()
                    stub.DeliveryMode = types.SimpleNamespace(PERSISTENT=2)
                    stub.Message = object
                sys.modules[stub_name] = stub

    from app.api.detect import router as detect_router

    test_app = FastAPI()
    test_app.include_router(detect_router, prefix="/api/v1/detect")
    client = TestClient(test_app)
    try:
        yield client
    finally:
        for mod in list(sys.modules.keys()):
            if mod not in saved_modules:
                del sys.modules[mod]
        sys.modules.update(saved_modules)
        if added_path and str(GATEWAY_DIR) in sys.path:
            sys.path.remove(str(GATEWAY_DIR))


# --------------------------------------------------------------------------
# 1. Batch Inference Per-Item Ensemble Telemetry Tests
# --------------------------------------------------------------------------


def test_predict_batch_attaches_per_item_ensemble_metadata(sample_png_bytes: bytes):
    """Verify predict_batch attaches ResNet-18 + MobileNetV3 submodel metadata on each item."""
    service = ImageDetectionService(enable_ensemble=True)
    batch_res = service.predict_batch(
        [("sample_a.png", sample_png_bytes), ("sample_b.png", sample_png_bytes)],
        profile="high_precision",
        chunk_size=2,
    )

    assert batch_res.model_version == MODEL_VERSION_ENSEMBLE
    assert batch_res.summary.successful_count == 2
    assert len(batch_res.results) == 2

    for item in batch_res.results:
        assert item.ensemble_metadata is not None
        assert isinstance(item.ensemble_metadata, EnsembleMetadata)
        assert len(item.ensemble_metadata.submodels) == 2
        assert {m.model_name for m in item.ensemble_metadata.submodels} == {
            "resnet18",
            "mobilenet_v3",
        }
        assert item.calibration is not None
        assert item.calibration.profile == "high_precision"
        assert item.calibration.operating_threshold == pytest.approx(0.8500, abs=0.001)


# --------------------------------------------------------------------------
# 2. API Gateway Image Proxy Routes & Query Parameter Forwarding Tests
# --------------------------------------------------------------------------


def test_gateway_image_profiles_proxy(gateway_client: TestClient):
    """Verify GET /api/v1/detect/image/profiles forwards calibrated profiles from image-service."""
    mock_payload = {
        "profiles": {
            "balanced": {
                "profile_name": "balanced",
                "name": "Balanced (Equal Error Rate)",
                "optimal_threshold": DEFAULT_OPERATING_THRESHOLD,
                "target_objective": "Min |FPR - FNR|",
                "description": "Balanced threshold",
                "expected_fpr": 0.025,
                "expected_fnr": 0.039,
            }
        },
        "default_profile": "balanced",
        "optimal_temperature": 0.55,
    }
    mock_resp = httpx.Response(
        status_code=status.HTTP_200_OK,
        json=mock_payload,
        request=httpx.Request(
            "GET", "http://mock-image-service:8004/api/detect/image/profiles"
        ),
    )

    with patch("httpx.AsyncClient.request", new_callable=AsyncMock) as mock_req:
        mock_req.return_value = mock_resp
        resp = gateway_client.get("/api/v1/detect/image/profiles")

    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["default_profile"] == "balanced"
    assert data["optimal_temperature"] == 0.55
    assert "balanced" in data["profiles"]


def test_gateway_direct_image_forwards_threshold_and_profile(
    gateway_client: TestClient, sample_png_bytes: bytes
):
    """Verify POST /api/v1/detect/image/direct forwards profile and threshold query params."""
    mock_payload = {
        "filename": "probe.png",
        "verdict": "REAL",
        "is_ai": False,
        "confidence": 0.99,
        "probabilities": {"real": 0.99, "ai_generated": 0.01},
        "image_metadata": {
            "width": 128,
            "height": 128,
            "channels": 3,
            "format": "PNG",
        },
        "latency_ms": 11.2,
        "model_version": MODEL_VERSION_ENSEMBLE,
        "device": "mps",
        "request_id": "gw-req-1",
    }
    mock_resp = httpx.Response(
        status_code=status.HTTP_200_OK,
        json=mock_payload,
        request=httpx.Request(
            "POST", "http://mock-image-service:8004/api/detect/image"
        ),
    )

    with patch("httpx.AsyncClient.request", new_callable=AsyncMock) as mock_req:
        mock_req.return_value = mock_resp
        resp = gateway_client.post(
            "/api/v1/detect/image/direct?profile=high_precision&threshold=0.85",
            files={"file": ("probe.png", sample_png_bytes, "image/png")},
        )

    assert resp.status_code == status.HTTP_200_OK
    _, kwargs = mock_req.call_args
    assert kwargs["params"] == {"threshold": 0.85, "profile": "high_precision"}


def test_gateway_direct_batch_and_base64_forward_params(
    gateway_client: TestClient, sample_png_bytes: bytes
):
    """Verify /image/direct-batch and /image/direct-base64 forward profile params cleanly."""
    mock_resp = httpx.Response(
        status_code=status.HTTP_200_OK,
        json={"ok": True},
        request=httpx.Request(
            "POST", "http://mock-image-service:8004/api/detect/image"
        ),
    )

    with patch("httpx.AsyncClient.request", new_callable=AsyncMock) as mock_req:
        mock_req.return_value = mock_resp
        resp_batch = gateway_client.post(
            "/api/v1/detect/image/direct-batch?profile=high_recall",
            files=[("files", ("a.png", sample_png_bytes, "image/png"))],
        )
        assert resp_batch.status_code == status.HTTP_200_OK
        _, kwargs_batch = mock_req.call_args
        assert kwargs_batch["params"] == {"profile": "high_recall"}

        resp_b64 = gateway_client.post(
            "/api/v1/detect/image/direct-base64?threshold=0.62",
            json={"image_data": "ZmFrZQ==", "filename": "probe.png"},
        )
        assert resp_b64.status_code == status.HTTP_200_OK
        _, kwargs_b64 = mock_req.call_args
        assert kwargs_b64["params"] == {"threshold": 0.62}


# --------------------------------------------------------------------------
# 3. Consumer Telemetry & Docker Deployment Config Verification
# --------------------------------------------------------------------------


def test_stub_consumer_preserves_calibration_and_ensemble_telemetry():
    """Verify async RabbitMQ image consumer stores probabilities, calibration, and ensemble data."""
    assert CONSUMER_PATH.is_file()
    content = CONSUMER_PATH.read_text(encoding="utf-8")

    assert 'summary_payload["probabilities"]' in content
    assert 'summary_payload["calibration"]' in content
    assert 'summary_payload["ensemble_metadata"]' in content
    assert 'threshold=payload.get("threshold")' in content
    assert 'profile=payload.get("profile")' in content


def test_docker_compose_mounts_checkpoints_volume():
    """Verify docker-compose.yml mounts ./checkpoints read-only inside forensics-image-service."""
    assert COMPOSE_PATH.is_file()
    content = COMPOSE_PATH.read_text(encoding="utf-8")

    assert "- ./checkpoints:/app/checkpoints:ro" in content


# --------------------------------------------------------------------------
# 4. Frontend Sprint 3 Week 5 UI & TypeScript Contract Verification
# --------------------------------------------------------------------------


def test_frontend_sprint3_types_and_ensemble_card():
    """Verify TypeScript interfaces and EnsembleCalibrationCard component completeness."""
    types_content = (FRONTEND_DIR / "src" / "types" / "image-detection.ts").read_text(
        encoding="utf-8"
    )
    for iface in [
        "interface SubModelPrediction",
        "interface EnsembleMetadata",
        "interface CalibrationMetadata",
        "interface ThresholdProfileInfo",
        "interface ThresholdProfilesResponse",
    ]:
        assert iface in types_content, f"Missing TypeScript {iface}"

    card_path = (
        FRONTEND_DIR
        / "src"
        / "components"
        / "image-detection"
        / "EnsembleCalibrationCard.tsx"
    )
    assert card_path.is_file(), "Missing EnsembleCalibrationCard.tsx"
    card_content = card_path.read_text(encoding="utf-8")
    assert "export function EnsembleCalibrationCard" in card_content
    assert "consensus_score" in card_content
    assert "disagreement_variance" in card_content
    assert "ResNet-18" in card_content
    assert "MobileNetV3-Small" in card_content
    assert "Confidence Tier" in card_content


def test_frontend_workbench_page_wires_profiles_and_ensemble_card():
    """Verify /image-detection page integrates getThresholdProfiles, pre-scan selector, and EnsembleCalibrationCard."""
    page_content = (
        FRONTEND_DIR / "src" / "app" / "image-detection" / "page.tsx"
    ).read_text(encoding="utf-8")

    assert "EnsembleCalibrationCard" in page_content
    assert "getThresholdProfiles" in page_content
    assert "activeProfile" in page_content
    assert "DEFAULT_FALLBACK_PROFILES" in page_content
    assert "useState<number>(0.47)" in page_content
    assert "detectImage(file, inferOptions)" in page_content
    assert "detectImageBatch(files, inferOptions)" in page_content
    assert "$\\tau$" not in page_content
