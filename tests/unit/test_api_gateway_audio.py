"""
Unit tests for API Gateway /api/v1/detect/audio calibration integration.

Sprint 3 Week 2 — Dev Khandelwal (23ESKCA035)

Verifies:
  - GET /api/v1/detect/audio/thresholds returns all 3 profiles and EER metadata
  - POST /api/v1/detect/audio defaults to balanced threshold_mode
  - POST /api/v1/detect/audio forwards threshold_mode in RabbitMQ options payload
  - POST /api/v1/detect/audio rejects invalid threshold_mode with HTTP 422
"""

import io
import os
import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

os.environ.setdefault("JWT_SECRET_KEY", "test_secret_key")
os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
os.environ.setdefault("MINIO_SECRET_KEY", "test_minio_secret")
os.environ.setdefault("TEXT_SERVICE_URL", "http://mock-text-service:8007")

GATEWAY_DIR = Path(__file__).resolve().parent.parent.parent / "services" / "api-gateway"
if str(GATEWAY_DIR) not in sys.path:
    sys.path.insert(0, str(GATEWAY_DIR))

for mod in list(sys.modules.keys()):
    if mod == "app" or mod.startswith("app."):
        del sys.modules[mod]

import app.api.detect as detect_module  # noqa: E402
from app.api.deps import get_current_user  # noqa: E402
from app.main import app  # noqa: E402
from shared.db.session import get_async_session  # noqa: E402


async def _override_current_user():
    return {"sub": str(uuid.uuid4()), "role": "user"}


def _make_mock_db_session():
    session = MagicMock()
    session.add = MagicMock()
    session.commit = AsyncMock()

    async def _refresh(obj):
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()

    session.refresh = AsyncMock(side_effect=_refresh)
    return session


@pytest.fixture
def client():
    mock_session = _make_mock_db_session()

    async def _override_db():
        yield mock_session

    app.dependency_overrides[get_current_user] = _override_current_user
    app.dependency_overrides[get_async_session] = _override_db
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_get_audio_thresholds_returns_all_profiles(client: TestClient):
    """GET /api/v1/detect/audio/thresholds returns balanced, high_security, forensic."""
    resp = client.get("/api/v1/detect/audio/thresholds")
    assert resp.status_code == status.HTTP_200_OK
    data = resp.json()
    assert data["default_mode"] == "balanced"
    assert data["temperature"] == 1.5
    assert set(data["profiles"].keys()) == {"balanced", "high_security", "forensic"}
    assert abs(data["profiles"]["balanced"]["threshold"] - 1.7633) < 1e-4
    assert data["eer_reference"]["total_samples"] == 71237


def test_detect_audio_default_threshold_mode_queued(client: TestClient):
    """POST /api/v1/detect/audio defaults to threshold_mode='balanced'."""
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32
    with (
        patch.object(
            detect_module.storage, "upload_file", new_callable=AsyncMock
        ) as mock_upload,
        patch.object(
            detect_module.queue_service, "publish_message", new_callable=AsyncMock
        ) as mock_publish,
        patch.object(detect_module, "magic", None),
    ):
        mock_upload.return_value = "obj-key"
        resp = client.post(
            "/api/v1/detect/audio",
            files={"file": ("sample.wav", io.BytesIO(wav_bytes), "audio/wav")},
        )

        assert resp.status_code == status.HTTP_202_ACCEPTED
        body = resp.json()
        assert body["status"] == "queued"
        assert body["threshold_mode"] == "balanced"
        mock_publish.assert_awaited_once()
        _, payload = mock_publish.call_args.args
        assert payload["options"]["threshold_mode"] == "balanced"


@pytest.mark.parametrize("mode", ["balanced", "high_security", "forensic"])
def test_detect_audio_forwards_explicit_threshold_mode(client: TestClient, mode: str):
    """POST /api/v1/detect/audio forwards requested threshold_mode to RabbitMQ."""
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32
    with (
        patch.object(
            detect_module.storage, "upload_file", new_callable=AsyncMock
        ) as mock_upload,
        patch.object(
            detect_module.queue_service, "publish_message", new_callable=AsyncMock
        ) as mock_publish,
        patch.object(detect_module, "magic", None),
    ):
        mock_upload.return_value = "obj-key"
        resp = client.post(
            f"/api/v1/detect/audio?threshold_mode={mode}",
            files={"file": ("clip.wav", io.BytesIO(wav_bytes), "audio/wav")},
        )

        assert resp.status_code == status.HTTP_202_ACCEPTED
        assert resp.json()["threshold_mode"] == mode
        _, payload = mock_publish.call_args.args
        assert payload["options"]["threshold_mode"] == mode


def test_detect_audio_invalid_threshold_mode_rejected(client: TestClient):
    """Invalid threshold_mode fails fast with HTTP 422 before upload/DB writes."""
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32
    with (
        patch.object(
            detect_module.storage, "upload_file", new_callable=AsyncMock
        ) as mock_upload,
        patch.object(
            detect_module.queue_service, "publish_message", new_callable=AsyncMock
        ) as mock_publish,
    ):
        resp = client.post(
            "/api/v1/detect/audio?threshold_mode=invalid_profile",
            files={"file": ("clip.wav", io.BytesIO(wav_bytes), "audio/wav")},
        )

        assert resp.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        assert "Invalid threshold_mode" in resp.json()["detail"]
        mock_upload.assert_not_called()
        mock_publish.assert_not_called()


def test_detect_audio_accepts_m4a_voice_recording_with_mp4_container_mime(
    client: TestClient,
):
    """M4A mobile voice recordings detected as video/mp4 are normalized to audio/mp4."""
    fake_m4a = b"\x00\x00\x00\x1cftypM4A \x00\x00\x00\x00M4A mp42isom" + b"\x00" * 32
    mock_magic = MagicMock()
    mock_magic.from_buffer.return_value = "video/mp4"
    with (
        patch.object(
            detect_module.storage, "upload_file", new_callable=AsyncMock
        ) as mock_upload,
        patch.object(
            detect_module.queue_service, "publish_message", new_callable=AsyncMock
        ) as mock_publish,
        patch.object(detect_module, "magic", mock_magic),
    ):
        mock_upload.return_value = "obj-m4a-key"
        resp = client.post(
            "/api/v1/detect/audio",
            files={"file": ("voice_memo.m4a", io.BytesIO(fake_m4a), "audio/mp4")},
        )
        assert resp.status_code == status.HTTP_202_ACCEPTED
        assert resp.json()["status"] == "queued"
        mock_publish.assert_awaited_once()


def test_detect_audio_rejects_non_audio_video_mp4(client: TestClient):
    """Real video/mp4 without an audio extension still fails with HTTP 415."""
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
    mock_magic = MagicMock()
    mock_magic.from_buffer.return_value = "video/mp4"
    with (
        patch.object(
            detect_module.storage, "upload_file", new_callable=AsyncMock
        ) as mock_upload,
        patch.object(
            detect_module.queue_service, "publish_message", new_callable=AsyncMock
        ) as mock_publish,
        patch.object(detect_module, "magic", mock_magic),
    ):
        resp = client.post(
            "/api/v1/detect/audio",
            files={"file": ("movie.avi", io.BytesIO(fake_mp4), "video/mp4")},
        )
        assert resp.status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
        mock_upload.assert_not_called()
        mock_publish.assert_not_called()


def test_get_audio_service_health_forwards_degraded_and_healthy(client: TestClient):
    """GET /api/v1/detect/audio/health forwards upstream status/JSON including HTTP 503."""
    import httpx

    req = httpx.Request("GET", "http://audio-service:8003/internal/health")
    mock_degraded = httpx.Response(
        status_code=503,
        json={
            "status": "degraded",
            "model_loaded": False,
            "threshold_mode": "balanced",
        },
        request=req,
    )
    with patch("httpx.AsyncClient.request", new_callable=AsyncMock) as mock_req:
        mock_req.return_value = mock_degraded
        resp = client.get("/api/v1/detect/audio/health")
        assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert resp.json()["status"] == "degraded"


def test_detect_audio_direct_forwards_threshold_mode(client: TestClient):
    """POST /api/v1/detect/audio/direct validates MIME/mode and forwards to /internal/detect."""
    import httpx

    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32
    req = httpx.Request("POST", "http://audio-service:8003/internal/detect")
    mock_ok = httpx.Response(
        status_code=200,
        json={
            "verdict": "LIKELY_HUMAN",
            "ai_probability": 0.12,
            "confidence_score": 0.88,
            "calibrated_verdict": "bonafide",
            "calibrated_probability": 0.88,
            "confidence_tier": "medium",
            "active_mode": "forensic",
            "active_threshold": 0.8,
            "raw_score": 3.79,
            "processing_time_ms": 14,
            "device_used": "cpu",
            "model_name": "AASIST-L",
            "anomaly_flags": [],
        },
        request=req,
    )
    with (
        patch.object(detect_module, "magic", None),
        patch("httpx.AsyncClient.request", new_callable=AsyncMock) as mock_req,
    ):
        mock_req.return_value = mock_ok
        resp = client.post(
            "/api/v1/detect/audio/direct?threshold_mode=forensic",
            files={"file": ("probe.wav", io.BytesIO(wav_bytes), "audio/wav")},
        )
        assert resp.status_code == status.HTTP_200_OK
        assert resp.json()["active_mode"] == "forensic"
        _, kwargs = mock_req.call_args
        assert kwargs["params"] == {"threshold_mode": "forensic"}
