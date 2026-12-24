"""
Unit & contract tests for Sprint 3 Week 7 — Audio/Gateway PR #11 parity & Sprint 4 prep.

Verifies:
  - QueueService.connect() keeps QUEUE_IMAGE_DETECTION single-declaration contract
  - QueueService.ensure_audio_queue() declares forensics.dlx, forensics.audio.dlx
    (bound with dlx.failed), and forensics.audio.detect with DLX args matching
    QueueConsumer.start() verbatim (preventing PRECONDITION_FAILED)
  - QueueService.publish_message() ensures audio topology before publishing to
    forensics.audio.detect once, and skips it for image-detection-queue
  - Both POST /api/v1/detect/audio (queued) and POST /api/v1/detect/audio/direct
    reject 0-byte uploads with HTTP 400 before touching MinIO, DB, RabbitMQ, or audio-service
  - docker-compose.yml and .env.example expose matching audio DLX, bucket, and service deps
  - frontend /health page renders live AudioServiceStatusRow backed by getAudioServiceInfo()
  - SpectrogramVisualizer generates valid PNG bytes for mono 16 kHz and stereo 44.1 kHz WAV
    and raises ValueError on empty input (runs in ML env with torch/torchaudio/librosa)
"""

import asyncio
import importlib.util
import io
import math
import os
import re
import struct
import sys
import uuid
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GATEWAY_DIR = REPO_ROOT / "services" / "api-gateway"
QUEUE_CONSUMER_PATH = (
    REPO_ROOT / "services" / "audio-service" / "app" / "services" / "queue_consumer.py"
)
SPECTROGRAM_PATH = (
    REPO_ROOT
    / "services"
    / "audio-service"
    / "app"
    / "services"
    / "spectrogram_visualizer.py"
)
COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"
HEALTH_PAGE_PATH = REPO_ROOT / "frontend" / "src" / "app" / "health" / "page.tsx"
AUDIO_STATUS_ROW_PATH = (
    REPO_ROOT
    / "frontend"
    / "src"
    / "components"
    / "audio-detection"
    / "AudioServiceStatusRow.tsx"
)

try:
    import fastapi  # noqa: F401
    import httpx  # noqa: F401
    import aio_pika  # noqa: F401
    import slowapi  # noqa: F401
    from fastapi import status
    from fastapi.testclient import TestClient

    HAS_GATEWAY_DEPS = True
except ImportError:
    HAS_GATEWAY_DEPS = False

try:
    import librosa  # noqa: F401
    import matplotlib  # noqa: F401
    import torch  # noqa: F401
    import torchaudio  # noqa: F401

    HAS_SPECTROGRAM_DEPS = True
except ImportError:
    HAS_SPECTROGRAM_DEPS = False


def _load_gateway_modules():
    """Import API Gateway modules cleanly without colliding with audio-service `app`."""
    os.environ.setdefault("JWT_SECRET_KEY", "test_secret_key")
    os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
    os.environ.setdefault("MINIO_SECRET_KEY", "test_minio_secret")
    os.environ.setdefault("TEXT_SERVICE_URL", "http://mock-text-service:8007")
    os.environ.setdefault("AUDIO_SERVICE_URL", "http://mock-audio-service:8003")

    if str(GATEWAY_DIR) not in sys.path:
        sys.path.insert(0, str(GATEWAY_DIR))

    for mod in list(sys.modules.keys()):
        if mod == "app" or mod.startswith("app."):
            del sys.modules[mod]

    import app.api.detect as detect_module
    import app.core.queue as queue_module
    from app.api.deps import get_current_user
    from app.core.config import settings
    from app.main import app as gateway_app
    from shared.db.session import get_async_session

    return (
        gateway_app,
        detect_module,
        queue_module,
        settings,
        get_current_user,
        get_async_session,
    )


def _make_wav_bytes(
    *, sample_rate: int = 16_000, duration_s: float = 2.0, channels: int = 1
) -> bytes:
    """Synthesize a deterministic sine-wave PCM16 WAV in memory."""
    num_frames = int(sample_rate * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            sample = int(12000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            packed = struct.pack("<h", sample)
            frames.extend(packed * channels)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _compose_service_block(service_name: str) -> str:
    text = COMPOSE_PATH.read_text(encoding="utf-8")
    after = text.split(f"\n  {service_name}:\n", 1)[1]
    return re.split(r"\n  (?=[\w-]+:\n)", after, maxsplit=1)[0]


@pytest.mark.skipif(not HAS_GATEWAY_DEPS, reason="API Gateway deps not installed")
def test_gateway_audio_topology_matches_consumer_dlx():
    """ensure_audio_queue() matches QueueConsumer.start() verbatim; connect() keeps 1 call."""
    _, _, queue_module, settings, _, _ = _load_gateway_modules()
    connection = AsyncMock()
    channel = connection.channel.return_value
    dlx_mock = AsyncMock()
    dlq_mock = AsyncMock()
    channel.declare_exchange = AsyncMock(return_value=dlx_mock)
    channel.declare_queue = AsyncMock(side_effect=[AsyncMock(), dlq_mock, AsyncMock()])

    qs = queue_module.QueueService()
    with patch.object(
        queue_module.aio_pika, "connect_robust", AsyncMock(return_value=connection)
    ):
        asyncio.run(qs.connect())
        channel.declare_queue.assert_awaited_once_with(
            settings.QUEUE_IMAGE_DETECTION, durable=True
        )
        assert qs._audio_topology_ready is False

        asyncio.run(qs.ensure_audio_queue())

    channel.declare_exchange.assert_awaited_once_with(
        "forensics.dlx", queue_module.aio_pika.ExchangeType.DIRECT, durable=True
    )
    assert channel.declare_queue.await_args_list[1].args == ("forensics.audio.dlx",)
    assert channel.declare_queue.await_args_list[1].kwargs == {"durable": True}
    dlq_mock.bind.assert_awaited_once_with(dlx_mock, routing_key="dlx.failed")
    assert channel.declare_queue.await_args_list[2].args == ("forensics.audio.detect",)
    assert channel.declare_queue.await_args_list[2].kwargs == {
        "durable": True,
        "arguments": {
            "x-dead-letter-exchange": "forensics.dlx",
            "x-dead-letter-routing-key": "dlx.failed",
        },
    }
    assert qs._audio_topology_ready is True

    consumer_src = QUEUE_CONSUMER_PATH.read_text(encoding="utf-8")
    assert '"forensics.dlx"' in consumer_src
    assert '"forensics.audio.dlx"' in consumer_src
    assert '"dlx.failed"' in consumer_src
    assert '"x-dead-letter-exchange": DLX_EXCHANGE_NAME' in consumer_src
    assert '"x-dead-letter-routing-key": DLX_ROUTING_KEY' in consumer_src


@pytest.mark.skipif(not HAS_GATEWAY_DEPS, reason="API Gateway deps not installed")
def test_publish_message_ensures_audio_topology_once():
    """Publishing to audio queue declares topology once; image queue skips it."""
    _, _, queue_module, settings, _, _ = _load_gateway_modules()
    qs = queue_module.QueueService()
    qs.channel = AsyncMock()
    qs.channel.default_exchange.publish = AsyncMock()
    qs.ensure_audio_queue = AsyncMock(
        side_effect=lambda: setattr(qs, "_audio_topology_ready", True)
    )

    asyncio.run(qs.publish_message(settings.QUEUE_IMAGE_DETECTION, {"job_id": "img"}))
    qs.ensure_audio_queue.assert_not_awaited()

    asyncio.run(qs.publish_message(settings.QUEUE_AUDIO_DETECTION, {"job_id": "a1"}))
    asyncio.run(qs.publish_message(settings.QUEUE_AUDIO_DETECTION, {"job_id": "a2"}))
    qs.ensure_audio_queue.assert_awaited_once()
    assert qs.channel.default_exchange.publish.await_count == 3


@pytest.mark.skipif(not HAS_GATEWAY_DEPS, reason="API Gateway deps not installed")
@pytest.mark.parametrize(
    "endpoint",
    ["/api/v1/detect/audio", "/api/v1/detect/audio/direct"],
)
def test_queued_and_direct_audio_reject_empty_bytes(endpoint: str):
    """0-byte audio uploads return HTTP 400 before storage, DB, queue, or HTTP calls."""
    (
        gateway_app,
        detect_module,
        _,
        _,
        get_current_user,
        get_async_session,
    ) = _load_gateway_modules()

    mock_session = MagicMock()
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    async def _override_user():
        return {"sub": str(uuid.uuid4()), "role": "user"}

    async def _override_db():
        yield mock_session

    gateway_app.dependency_overrides[get_current_user] = _override_user
    gateway_app.dependency_overrides[get_async_session] = _override_db

    try:
        with (
            patch.object(
                detect_module.storage, "upload_file", new_callable=AsyncMock
            ) as mock_upload,
            patch.object(
                detect_module.queue_service,
                "publish_message",
                new_callable=AsyncMock,
            ) as mock_publish,
            patch.object(detect_module.httpx, "AsyncClient") as mock_http_client,
        ):
            client = TestClient(gateway_app)
            resp = client.post(
                endpoint,
                files={"file": ("empty.wav", io.BytesIO(b""), "audio/wav")},
            )
            assert resp.status_code == status.HTTP_400_BAD_REQUEST
            assert "empty" in resp.json()["detail"].lower()
            mock_upload.assert_not_awaited()
            mock_publish.assert_not_awaited()
            mock_session.commit.assert_not_awaited()
            mock_http_client.assert_not_called()
    finally:
        gateway_app.dependency_overrides.clear()


def test_compose_and_env_audio_parity():
    """docker-compose.yml and .env.example expose matching audio DLX, bucket & deps."""
    audio_block = _compose_service_block("audio-service")
    gateway_block = _compose_service_block("api-gateway")

    for var in (
        "AUDIO_WORKER_DLX_EXCHANGE",
        "AUDIO_WORKER_DLX_QUEUE",
        "AUDIO_WORKER_DLX_ROUTING_KEY",
    ):
        assert re.search(
            rf"^      {var}: \S", audio_block, re.M
        ), f"audio-service missing {var}"
        assert re.search(
            rf"^      {var}: \S", gateway_block, re.M
        ), f"api-gateway missing {var}"

    assert re.search(
        r"^      MINIO_BUCKET_UPLOADS: \S", gateway_block, re.M
    ), "api-gateway missing MINIO_BUCKET_UPLOADS"
    assert "minio:\n        condition: service_healthy" in audio_block
    assert "audio-service:\n        condition: service_started" in gateway_block

    env_text = ENV_EXAMPLE_PATH.read_text(encoding="utf-8")
    for key in (
        "MINIO_BUCKET=",
        "AUDIO_THRESHOLD_MODE=",
        "AUDIO_WORKER_MAX_RETRIES=",
        "AUDIO_WORKER_RETRY_BASE_DELAY_S=",
        "AUDIO_WORKER_INFERENCE_TIMEOUT_S=",
        "AUDIO_WORKER_DOWNLOAD_TIMEOUT_S=",
        "AUDIO_WORKER_DLX_EXCHANGE=",
        "AUDIO_WORKER_DLX_QUEUE=",
        "AUDIO_WORKER_DLX_ROUTING_KEY=",
        "NEXT_PUBLIC_API_URL=",
    ):
        assert key in env_text, f".env.example missing {key}"


def test_health_page_renders_live_audio_status_row():
    """Health page wires AudioServiceStatusRow backed by getAudioServiceInfo()."""
    health_src = HEALTH_PAGE_PATH.read_text(encoding="utf-8")
    assert "AudioServiceStatusRow" in health_src
    assert "<AudioServiceStatusRow />" in health_src

    row_src = AUDIO_STATUS_ROW_PATH.read_text(encoding="utf-8")
    assert "getAudioServiceInfo" in row_src
    assert "describeAudioError" in row_src
    assert "degraded" in row_src
    assert "bg-amber-500" in row_src
    assert 'role="status"' in row_src


@pytest.mark.skipif(
    not HAS_SPECTROGRAM_DEPS,
    reason="torch/torchaudio/librosa/matplotlib not installed in this environment",
)
def test_spectrogram_visualizer_generates_png_and_guards_empty():
    """Sprint 4 prep: SpectrogramVisualizer returns valid PNG bytes and rejects empty input."""
    spec = importlib.util.spec_from_file_location(
        "spectrogram_visualizer_mod", SPECTROGRAM_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    viz = mod.SpectrogramVisualizer()

    with pytest.raises(ValueError, match="Empty audio input"):
        asyncio.run(viz.generate(b"", 0.5))

    for sr, dur, ch in ((16_000, 2.0, 1), (44_100, 1.0, 2)):
        wav_bytes = _make_wav_bytes(sample_rate=sr, duration_s=dur, channels=ch)
        png_bytes = asyncio.run(viz.generate(wav_bytes, 0.87))
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png_bytes) > 1024
