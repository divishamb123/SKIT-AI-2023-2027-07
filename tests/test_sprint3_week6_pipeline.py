"""
test_sprint3_week6_pipeline.py — An image job from upload to result

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

Runs the gateway routes, the queue consumer and the image API in one process, with real
job rows in an SQLite table. Stand-ins replace RabbitMQ (a list), MinIO (a dictionary)
and the two neural networks (image_stub.py). It does not test the containers.
"""

import asyncio
import contextlib
import importlib.util
import json
from pathlib import Path
import re
import types
from unittest.mock import AsyncMock
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from shared.db.models import Base
from shared.db.session import get_async_session
from src.image_detector import api
from src.image_detector.config import MAX_FILE_SIZE_BYTES, load_ensemble_config
from tests.image_stub import image_bytes, make_stub_service

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONSUMER_PATH = PROJECT_ROOT / "services" / "stub-consumer" / "main.py"
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"
RED, BLUE = image_bytes((255, 0, 0)), image_bytes((0, 0, 255))


class AsyncSessionShim:
    """Async face for a normal SQLAlchemy session (no async SQLite driver needed)."""

    def __init__(self, engine):
        self._session = Session(engine, expire_on_commit=False)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self._session.close()

    def add(self, row):
        self._session.add(row)

    async def get(self, model, key):
        return self._session.get(model, key)

    async def execute(self, statement):
        return self._session.execute(statement)

    async def commit(self):
        self._session.commit()

    async def refresh(self, row):
        self._session.refresh(row)


class QueuedMessage:
    """The parts of an aio_pika message that the consumer uses."""

    def __init__(self, payload):
        self.body = json.dumps(payload).encode()
        self.outcome = None

    @contextlib.asynccontextmanager
    async def process(self, ignore_processed=False):
        yield self

    async def ack(self):
        self.outcome = "ack"

    async def reject(self, requeue=False):
        self.outcome = "reject"


class Pipeline:
    """Uploads through the gateway, runs the consumer, reads the job back."""

    def __init__(self, gateway, monkeypatch):
        self.queue, self.files, self.user = [], {}, {"sub": str(uuid.uuid4())}
        engine = create_engine(
            "sqlite://",
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(engine)

        async def publish(queue_name, body):
            self.queue.append((queue_name, body))

        async def upload(key, data, content_type):
            self.files[key] = data

        async def session():
            async with AsyncSessionShim(engine) as db:
                yield db

        monkeypatch.setattr(gateway.detect.queue_service, "publish_message", publish)
        monkeypatch.setattr(gateway.detect.storage, "upload_file", upload)
        monkeypatch.setattr(api, "_service", make_stub_service())
        self.transport = httpx.ASGITransport(app=api.create_app())
        client_to_service = types.SimpleNamespace(
            AsyncClient=lambda **kw: httpx.AsyncClient(transport=self.transport, **kw),
            HTTPStatusError=httpx.HTTPStatusError,
            RequestError=httpx.RequestError,
        )
        monkeypatch.setattr(gateway.detect, "httpx", client_to_service)

        monkeypatch.setenv("RABBITMQ_URL", "amqp://test")
        monkeypatch.setenv("MINIO_SECRET_KEY", "test")
        spec = importlib.util.spec_from_file_location("image_consumer", CONSUMER_PATH)
        self.consumer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.consumer)
        monkeypatch.setattr(self.consumer, "httpx", client_to_service)
        monkeypatch.setattr(
            self.consumer, "async_session_maker", lambda: AsyncSessionShim(engine)
        )
        monkeypatch.setattr(
            self.consumer, "_download_from_minio", self.files.__getitem__
        )

        app = FastAPI()
        app.include_router(gateway.detect.router, prefix="/api/v1/detect")
        app.include_router(gateway.jobs.router, prefix="/api/v1/jobs")
        app.dependency_overrides[get_async_session] = session
        app.dependency_overrides[gateway.deps.get_current_user] = lambda: self.user
        self.client = TestClient(app)

    def upload(self, content=RED, query="", name="photo.png"):
        return self.client.post(
            f"/api/v1/detect/image{query}",
            files={"file": (name, content, "image/png")},
        )

    def consume(self):
        _, body = self.queue.pop(0)
        message = QueuedMessage(body)
        asyncio.run(self.consumer.process_message(message))
        return message.outcome

    def job(self, job_id):
        return self.client.get(f"/api/v1/jobs/{job_id}")


@pytest.fixture
def pipeline(gateway, monkeypatch):
    return Pipeline(gateway, monkeypatch)


@pytest.mark.parametrize(
    "content,verdict", [(RED, "AI_GENERATED"), (BLUE, "REAL")], ids=["ai", "real"]
)
def test_upload_becomes_a_readable_result(pipeline, content, verdict):
    response = pipeline.upload(content)
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    waiting = pipeline.job(job_id).json()
    assert (waiting["status"], waiting["result"]) == ("queued", None)

    assert pipeline.consume() == "ack"
    done = pipeline.job(job_id).json()
    assert done["status"] == "completed"
    assert done["completed_at"]
    assert done["error_message"] is None
    assert done["result"]["verdict"] == verdict
    assert len(done["result"]["ensemble_metadata"]["submodels"]) == 2


@pytest.mark.parametrize(
    "query,profile,tau",
    [
        ("", "balanced", 0.5),
        ("?profile=high_precision", "high_precision", 0.9),
        ("?threshold=0.73", "custom", 0.73),
    ],
)
def test_queued_and_direct_routes_agree(pipeline, query, profile, tau):
    """The same image and settings must give the same answer on both routes."""
    job_id = pipeline.upload(query=query).json()["job_id"]
    pipeline.consume()
    queued = pipeline.job(job_id).json()["result"]
    direct = pipeline.client.post(
        f"/api/v1/detect/image/direct{query}",
        files={"file": ("photo.png", RED, "image/png")},
    ).json()
    assert queued["calibration"]["profile"] == profile
    assert queued["calibration"]["operating_threshold"] == tau
    for key in ("verdict", "confidence", "probabilities", "calibration"):
        assert queued[key] == direct[key]


def test_rejected_image_fails_with_the_reason(pipeline):
    """A 32x32 image passes the upload checks but the image service refuses it."""
    job_id = pipeline.upload(image_bytes(size=(32, 32))).json()["job_id"]
    assert pipeline.consume() == "reject"
    job = pipeline.job(job_id).json()
    assert (job["status"], job["result"]) == ("failed", None)
    assert "DIMENSION_TOO_SMALL" in job["error_message"]


def test_stopped_image_service_fails_the_job(pipeline):
    job_id = pipeline.upload().json()["job_id"]

    async def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    pipeline.transport = httpx.MockTransport(refuse)
    pipeline.consume()
    job = pipeline.job(job_id).json()
    assert (job["status"], job["result"]) == ("failed", None)
    assert "unreachable" in job["error_message"]


def test_bad_requests_are_refused_before_queueing(pipeline):
    assert pipeline.upload(query="?profile=typo").status_code == 422
    assert pipeline.upload(query="?threshold=1.5").status_code == 422
    assert pipeline.upload(b"0" * (MAX_FILE_SIZE_BYTES + 1)).status_code == 413
    assert pipeline.upload(b"").status_code == 400
    assert pipeline.queue == []
    assert pipeline.files == {}


def test_a_job_is_private_to_its_owner(pipeline):
    job_id = pipeline.upload().json()["job_id"]
    pipeline.user = {"sub": str(uuid.uuid4())}
    assert pipeline.job(job_id).status_code == 404


def test_gateway_limits_match_the_image_service(gateway):
    assert gateway.detect.MAX_IMAGE_FILE_SIZE == MAX_FILE_SIZE_BYTES
    assert gateway.detect.ALLOWED_IMAGE_PROFILES == set(
        load_ensemble_config()["profiles"]
    )


def test_gateway_declares_the_queue_the_consumer_reads(gateway, monkeypatch):
    """Otherwise RabbitMQ drops images uploaded before the consumer first starts."""
    connection = AsyncMock()
    monkeypatch.setattr(
        gateway.queue.aio_pika, "connect_robust", AsyncMock(return_value=connection)
    )
    asyncio.run(gateway.queue.QueueService().connect())
    declare = connection.channel.return_value.declare_queue
    declare.assert_awaited_once_with("image-detection-queue", durable=True)
    source = CONSUMER_PATH.read_text(encoding="utf-8")
    assert "declare_queue(QUEUE_NAME, durable=True)" in source


@pytest.mark.parametrize(
    "service,names",
    [
        ("api-gateway", ("JWT_SECRET_KEY", "DATABASE_URL", "IMAGE_SERVICE_URL")),
        ("init-db", ("POSTGRES_HOST",)),
        ("auth-service", ("JWT_SECRET_KEY", "REDIS_URI")),
        ("stub-consumer", ("DATABASE_URL", "RABBITMQ_URL", "IMAGE_SERVICE_URL")),
    ],
)
def test_compose_sets_what_the_image_route_needs(service, names):
    """Each container on the route gets the settings its code reads."""
    text = COMPOSE_PATH.read_text(encoding="utf-8")
    block = re.split(r"\n  (?=[\w-]+:\n)", text.split(f"\n  {service}:\n")[1])[0]
    for name in names:
        assert re.search(rf"^      {name}: \S", block, re.M), f"{service}: {name}"
