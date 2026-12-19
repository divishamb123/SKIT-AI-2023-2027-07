"""
test_sprint3_week5_fullstack.py — Gateway, queue worker, container layout and UI wiring

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)
"""

import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import AsyncMock, patch

from fastapi import status
from fastapi.testclient import TestClient
import httpx
import numpy as np
from PIL import Image
import pytest

from src.image_detector.config import MODEL_VERSION_ENSEMBLE
from tests.image_stub import make_stub_service

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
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


# --------------------------------------------------------------------------
# 1. Batch Inference Per-Item Ensemble Telemetry Tests
# --------------------------------------------------------------------------


def test_predict_batch_attaches_per_item_ensemble_metadata(sample_png_bytes: bytes):
    """Every batch item carries its own detector scores and threshold details."""
    batch = make_stub_service().predict_batch(
        [("sample_a.png", sample_png_bytes), ("sample_b.png", sample_png_bytes)],
        profile="high_precision",
        chunk_size=2,
    )
    assert batch.model_version == MODEL_VERSION_ENSEMBLE
    assert len(batch.results) == 2
    for item in batch.results:
        assert [m.model_name for m in item.ensemble_metadata.submodels] == [
            "cnndetection",
            "grag2021_ldm",
        ]
        assert item.calibration.profile == "high_precision"
        assert item.calibration.operating_threshold == 0.9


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
                "optimal_threshold": 0.5,
                "target_objective": "Min |FPR - FNR|",
                "description": "Balanced threshold",
                "expected_fpr": 0.025,
                "expected_fnr": 0.039,
            }
        },
        "default_profile": "balanced",
        "fitted_on": "tuning split",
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
    assert data["fitted_on"] == "tuning split"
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


def test_docker_compose_runs_the_image_service():
    """docker-compose.yml starts the service on port 8004 with the weights mounted."""
    content = COMPOSE_PATH.read_text(encoding="utf-8")

    for line in (
        "image-service:",
        "services/image-service/Dockerfile",
        "8004:8004",
        "IMAGE_SERVICE_URL",
        "- ./checkpoints:/app/checkpoints:ro",
    ):
        assert line in content


def test_service_starts_from_the_container_layout(tmp_path: Path):
    """
    Copy the files the Dockerfile copies and import the app there. In the container
    main.py is /app/app/main.py, two levels below the folder that holds src/.
    """
    dockerfile = PROJECT_ROOT / "services" / "image-service" / "Dockerfile"
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[:1] == ["COPY"] and not parts[1].startswith("--from"):
            source = PROJECT_ROOT / parts[1]
            if source.is_dir():
                shutil.copytree(source, tmp_path / parts[2], dirs_exist_ok=True)
    assert (tmp_path / "config" / "image_ensemble.json").is_file()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    code = "import app.main as m; assert m.app.title == 'Image Detection Service'"
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr


# --------------------------------------------------------------------------
# 4. Frontend: no invented results
# --------------------------------------------------------------------------


@pytest.mark.parametrize("page", ["image-detection", "dashboard"])
def test_pages_show_only_service_results(page: str):
    """Result pages must call the service and hold no simulated scores."""
    source = (FRONTEND_DIR / "src" / "app" / page / "page.tsx").read_text("utf-8")
    assert "detectImage(" in source
    assert "describeImageError(" in source
    for word in ("simulat", "Math.random", "useState<number>(0."):
        assert word not in source, f"{page} contains '{word}'"


def test_member_names_match_the_service():
    """The result card labels the two detectors by the names the API returns."""
    card = FRONTEND_DIR / "src/components/image-detection/EnsembleCalibrationCard.tsx"
    source = card.read_text(encoding="utf-8")
    for member in make_stub_service().detector.weights:
        assert f"{member}: {{" in source
    assert "members_disagree" in source
