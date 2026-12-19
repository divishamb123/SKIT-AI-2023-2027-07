"""
conftest.py — Loads the real API Gateway routes for the image tests

Member: Divisha Manak Bohra (23ESKCA038)
"""

import importlib
import os
from pathlib import Path
import sys
import types
from unittest.mock import AsyncMock

import pytest

GATEWAY_DIR = Path(__file__).resolve().parent.parent / "services" / "api-gateway"


def _stub_missing_packages() -> None:
    """Stand-ins for the broker, storage and rate-limit packages if not installed."""

    class _NoopLimiter:
        def __init__(self, *args, **kwargs):
            pass

        def limit(self, *args, **kwargs):
            return lambda fn: fn

    contents = {
        "slowapi": {"Limiter": _NoopLimiter, "__path__": []},
        "slowapi.util": {"get_remote_address": lambda *a, **k: "127.0.0.1"},
        "minio": {"Minio": lambda *a, **k: None, "__path__": []},
        "minio.error": {"S3Error": Exception},
        "aio_pika": {
            "connect_robust": AsyncMock(),
            "DeliveryMode": types.SimpleNamespace(PERSISTENT=2),
            "Message": object,
            "IncomingMessage": object,
        },
    }
    for name, attributes in contents.items():
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            vars(stub).update(attributes)
            sys.modules[name] = stub


@pytest.fixture(scope="module")
def gateway():
    """The gateway's own modules: ``detect``, ``jobs``, ``deps`` and ``queue``."""
    os.environ.setdefault("JWT_SECRET_KEY", "test_secret_key")
    os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
    os.environ.setdefault("MINIO_SECRET_KEY", "test_minio_secret")
    os.environ.setdefault("IMAGE_SERVICE_URL", "http://mock-image-service:8004")

    saved_modules, saved_path = dict(sys.modules), list(sys.path)
    for name in list(sys.modules):
        if name == "app" or name.startswith("app."):
            del sys.modules[name]
    sys.path.insert(0, str(GATEWAY_DIR))
    _stub_missing_packages()
    try:
        yield types.SimpleNamespace(
            detect=importlib.import_module("app.api.detect"),
            jobs=importlib.import_module("app.api.jobs"),
            deps=importlib.import_module("app.api.deps"),
            queue=importlib.import_module("app.core.queue"),
        )
    finally:
        for name in set(sys.modules) - set(saved_modules):
            del sys.modules[name]
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


@pytest.fixture(scope="module")
def gateway_client(gateway):
    """Client for the gateway's detection routes."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(gateway.detect.router, prefix="/api/v1/detect")
    return TestClient(app)
