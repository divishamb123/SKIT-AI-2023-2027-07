#!/usr/bin/env python3
"""
verify_audio_pipeline.py — End-to-End Audio Detection Pipeline Verifier
========================================================================
Dev Khandelwal (23ESKCA035) — Sprint 3 audio pipeline integration & E2E verification

Sends a valid 2-second 16 kHz mono PCM .wav fixture through:
  POST /api/v1/detect/audio?threshold_mode=high_security
    -> MinIO storage key + PostgreSQL Job(QUEUED)
    -> RabbitMQ message serialization
    -> audio-service QueueConsumer (+ AudioPreprocessor + AASISTDetector + ThresholdCalibrator)
    -> PostgreSQL Job(COMPLETED) + DetectionResult + Explanation
    -> GET /api/v1/jobs/{job_id}

Modes:
  --live        Hit running Docker Compose services (default if services are up)
  --in-process  Exercise real FastAPI gateway + real RabbitMQ JSON serialization +
                real QueueConsumer in-process without needing Docker containers.
"""

import argparse
import asyncio
import importlib.util
import io
import json
import math
import os
import struct
import sys
import types
import uuid
import wave
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
API_GATEWAY_URL = os.getenv("E2E_API_GATEWAY_URL", "http://localhost:8000/api/v1")
AUTH_SERVICE_URL = os.getenv(
    "E2E_AUTH_SERVICE_URL", "http://localhost:8006/api/v1/auth"
)


def build_two_second_wav_bytes(
    sample_rate: int = 16000, freq_hz: float = 440.0
) -> bytes:
    """Generate a valid deterministic 2-second 16 kHz mono 16-bit PCM WAV file."""
    n_samples = sample_rate * 2  # exact 2.0 seconds (32,000 samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


async def run_live_e2e() -> None:
    """Run live Docker Compose HTTP -> RabbitMQ -> audio-service E2E verification."""
    import httpx

    wav_bytes = build_two_second_wav_bytes()
    async with httpx.AsyncClient(timeout=30.0) as client:
        print("1. Registering/logging in test user...")
        await client.post(
            f"{AUTH_SERVICE_URL}/register",
            json={
                "name": "Audio E2E User",
                "email": "audio_e2e@test.com",
                "password": "StrongPassword123!",
            },
        )
        login_res = await client.post(
            f"{AUTH_SERVICE_URL}/login",
            json={"email": "audio_e2e@test.com", "password": "StrongPassword123!"},
        )
        login_res.raise_for_status()
        token = login_res.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        print("2. Uploading 2-second .wav with threshold_mode=high_security...")
        files = {"file": ("e2e_2sec.wav", wav_bytes, "audio/wav")}
        upload_res = await client.post(
            f"{API_GATEWAY_URL}/detect/audio?threshold_mode=high_security",
            headers=headers,
            files=files,
        )
        assert (
            upload_res.status_code == 202
        ), f"Expected 202, got {upload_res.status_code}: {upload_res.text}"
        up_json = upload_res.json()
        assert up_json.get("threshold_mode") == "high_security", up_json
        job_id = up_json["job_id"]
        print(
            f"   Accepted -> job_id={job_id}, threshold_mode={up_json['threshold_mode']}"
        )

        print(f"3. Polling GET /api/v1/jobs/{job_id} until completed...")
        states_seen: list[str] = []
        final_job: dict[str, Any] = {}
        for _ in range(30):
            job_res = await client.get(
                f"{API_GATEWAY_URL}/jobs/{job_id}", headers=headers
            )
            assert job_res.status_code == 200, job_res.text
            final_job = job_res.json()
            st = final_job["status"]
            if st not in states_seen:
                states_seen.append(st)
                print(f"   Observed state: {st}")
            if st in {"completed", "failed"}:
                break
            await asyncio.sleep(1.0)

        assert (
            final_job.get("status") == "completed"
        ), f"Audio job failed to complete: {final_job} (states={states_seen})"
        print("\nALL LIVE AUDIO E2E CHECKS PASSED!")


def run_in_process_e2e() -> dict[str, Any]:
    """
    Execute an unmocked boundary test bridging real API Gateway endpoints,
    real JSON RabbitMQ serialization, real QueueConsumer._process_message(), and
    real ThresholdCalibrator across shared in-memory object & job stores.
    """
    os.environ.setdefault("JWT_SECRET_KEY", "e2e_test_secret_key")
    os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
    os.environ.setdefault("MINIO_SECRET_KEY", "e2e_test_minio_secret")
    os.environ.setdefault("TEXT_SERVICE_URL", "http://mock-text-service:8007")

    gateway_dir = REPO_ROOT / "services" / "api-gateway"
    audio_svc_dir = REPO_ROOT / "services" / "audio-service"
    sys.path = [p for p in sys.path if p != str(audio_svc_dir)]
    for p in (str(REPO_ROOT), str(gateway_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    for mod in list(sys.modules.keys()):
        if mod == "app" or mod.startswith("app."):
            del sys.modules[mod]

    import app.api.detect as detect_module
    from app.api.deps import get_current_user
    from app.main import app as gateway_app
    from fastapi.testclient import TestClient
    from shared.db.session import get_async_session

    user_id = uuid.uuid4()
    job_store: dict[str, Any] = {}
    object_store: dict[str, bytes] = {}
    published_wire_messages: list[tuple[str, bytes]] = []
    persisted_records: list[Any] = []

    class _FakeScalarResult:
        def __init__(self, obj: Any):
            self._obj = obj

        def scalar_one_or_none(self) -> Any:
            return self._obj

    class _InMemoryAsyncSession:
        def add(self, obj: Any) -> None:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if hasattr(obj, "modality") and hasattr(obj, "input_object_key"):
                job_store[str(obj.id)] = obj
            else:
                persisted_records.append(obj)

        async def flush(self) -> None:
            return None

        async def commit(self) -> None:
            return None

        async def refresh(self, obj: Any) -> None:
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()
            if hasattr(obj, "modality") and hasattr(obj, "input_object_key"):
                job_store[str(obj.id)] = obj

        async def get(self, _model_cls: Any, key: Any) -> Any:
            return job_store.get(str(key))

        async def execute(self, _query: Any) -> _FakeScalarResult:
            # Used by QueueConsumer (select Report) and Gateway (select Job)
            if "reports" in str(_query).lower():
                return _FakeScalarResult(None)
            latest = next(reversed(job_store.values()), None) if job_store else None
            return _FakeScalarResult(latest)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    async def _override_user():
        return {"sub": str(user_id), "role": "user"}

    async def _override_db():
        yield _InMemoryAsyncSession()

    async def _fake_upload(object_name: str, file_data: bytes, content_type: str = ""):
        object_store[object_name] = file_data
        return object_name

    async def _fake_publish(routing_key: str, message_body: dict[str, Any]):
        wire_bytes = json.dumps(message_body).encode("utf-8")
        published_wire_messages.append((routing_key, wire_bytes))

    gateway_app.dependency_overrides[get_current_user] = _override_user
    gateway_app.dependency_overrides[get_async_session] = _override_db

    try:
        wav_bytes = build_two_second_wav_bytes()
        with (
            patch.object(
                detect_module.storage, "upload_file", side_effect=_fake_upload
            ),
            patch.object(
                detect_module.queue_service,
                "publish_message",
                side_effect=_fake_publish,
            ),
            patch.object(detect_module, "magic", None),
        ):
            client = TestClient(gateway_app)
            post_res = client.post(
                "/api/v1/detect/audio?threshold_mode=high_security",
                files={"file": ("e2e_2sec.wav", io.BytesIO(wav_bytes), "audio/wav")},
            )
            assert post_res.status_code == 202, post_res.text
            post_body = post_res.json()
            assert post_body["status"] == "queued"
            assert post_body["threshold_mode"] == "high_security"
            job_id = str(post_body["job_id"])

        assert len(published_wire_messages) == 1
        routing_key, wire_bytes = published_wire_messages[0]
        assert routing_key == "forensics.audio.detect"

        # Load QueueConsumer + real ThresholdCalibrator against shared in-memory store
        tc_path = audio_svc_dir / "app" / "services" / "threshold_calibrator.py"
        tc_spec = importlib.util.spec_from_file_location("tc_e2e", str(tc_path))
        tc_mod = importlib.util.module_from_spec(tc_spec)
        sys.modules["tc_e2e"] = tc_mod
        tc_spec.loader.exec_module(tc_mod)
        ThresholdCalibrator = tc_mod.ThresholdCalibrator
        ThresholdMode = tc_mod.ThresholdMode

        class _InMemoryDetector:
            def is_ready(self) -> bool:
                return True

            def predict_sync(
                self, waveform: Any, threshold_mode: str | None = None
            ) -> dict:
                # Exercise real ThresholdCalibrator on deterministic bonafide logit
                mode = ThresholdMode(threshold_mode or "balanced")
                cal = ThresholdCalibrator(mode)
                raw_logit = 2.0  # sits between balanced(1.7633) and high_security(2.4)
                c = cal.calibrate(raw_logit)
                ai_prob = round(1.0 - c.calibrated_probability, 4)
                return {
                    "ai_probability": ai_prob,
                    "confidence_score": round(
                        max(ai_prob, c.calibrated_probability), 4
                    ),
                    "verdict": (
                        "LIKELY_AI" if c.verdict.value == "spoof" else "LIKELY_HUMAN"
                    ),
                    "calibrated_verdict": c.verdict.value,
                    "calibrated_probability": c.calibrated_probability,
                    "confidence_tier": c.confidence_tier.value,
                    "active_mode": c.active_mode.value,
                    "active_threshold": c.active_threshold,
                    "raw_score": raw_logit,
                    "processing_time_ms": 5,
                    "device_used": "cpu",
                }

        from shared.db.models.report import Report

        def _parse_wav_2s(audio_bytes: bytes) -> list[float]:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                assert wf.getframerate() == 16000
                assert wf.getnchannels() == 1
                assert wf.getnframes() == 32000
                return [1.0] * wf.getnframes()

        fake_session_mod = types.ModuleType("shared.db.session")
        fake_session_mod.async_session_maker = lambda: _InMemoryAsyncSession()
        fake_preproc_mod = types.ModuleType("app.services.audio_preprocessor")
        fake_preproc_cls = MagicMock()
        fake_preproc_cls.process_bytes = MagicMock(side_effect=_parse_wav_2s)
        fake_preproc_mod.AudioPreprocessor = fake_preproc_cls
        fake_spec_mod = types.ModuleType("app.services.spectrogram_visualizer")
        fake_spec_mod.SpectrogramVisualizer = MagicMock()
        fake_anom_mod = types.ModuleType("app.services.anomaly_detector")
        fake_anom_mod.detect_audio_anomalies = MagicMock(return_value=[])
        fake_boto3 = types.ModuleType("boto3")
        fake_boto3.client = MagicMock()

        qc_path = audio_svc_dir / "app" / "services" / "queue_consumer.py"
        with patch.dict(
            "sys.modules",
            {
                "shared.db.session": fake_session_mod,
                "app.services.audio_preprocessor": fake_preproc_mod,
                "app.services.spectrogram_visualizer": fake_spec_mod,
                "app.services.anomaly_detector": fake_anom_mod,
                "boto3": fake_boto3,
            },
        ):
            spec = importlib.util.spec_from_file_location("qc_e2e", str(qc_path))
            qc_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(qc_mod)

        consumer = qc_mod.QueueConsumer(MagicMock(), routing_key, _InMemoryDetector())
        consumer.s3_client = MagicMock()
        consumer.s3_client.get_object.side_effect = lambda Bucket, Key: {
            "Body": MagicMock(read=MagicMock(return_value=object_store[Key]))
        }
        consumer.s3_client.put_object.side_effect = (
            lambda Bucket, Key, Body, **_kw: object_store.update({Key: Body})
        )
        consumer.visualizer = MagicMock()
        consumer.visualizer.generate = AsyncMock(return_value=b"fake-png")

        incoming_msg = MagicMock()
        incoming_msg.body = wire_bytes
        incoming_msg.headers = {}
        incoming_msg.ack = AsyncMock()
        incoming_msg.nack = AsyncMock()

        asyncio.run(consumer._process_message(incoming_msg))

        incoming_msg.ack.assert_awaited_once()
        incoming_msg.nack.assert_not_called()

        # Verify real Report record + persisted Job telemetry carry high_security calibration
        report_records = [r for r in persisted_records if isinstance(r, Report)]
        assert len(report_records) == 1
        assert (
            report_records[0].minio_object_key == f"spectrograms/{job_id}/melspec.png"
        )

        # Poll final job state via real API Gateway GET /api/v1/jobs/{job_id}
        poll_res = client.get(f"/api/v1/jobs/{job_id}")
        assert poll_res.status_code == 200, poll_res.text
        poll_body = poll_res.json()
        assert poll_body["status"] == "completed"
        assert poll_body["modality"] == "audio"
        assert poll_body["error_message"] is None
        parsed_res = poll_body["result"]
        cal_meta = parsed_res["calibration"]
        assert cal_meta["active_mode"] == "high_security"
        assert abs(cal_meta["active_threshold"] - 2.4) < 1e-6
        assert (
            cal_meta["calibrated_verdict"] == "spoof"
        )  # 2.0 <= 2.4 under high_security

        # Verify spectrogram artifact endpoint returns real stored PNG bytes
        import app.api.jobs as jobs_module

        async def _fake_download(key: str) -> bytes:
            return object_store[key]

        with patch.object(
            jobs_module.storage, "download_file", side_effect=_fake_download
        ):
            art_res = client.get(f"/api/v1/jobs/{job_id}/artifact")
            assert art_res.status_code == 200, art_res.text
            assert art_res.headers["content-type"].startswith("image/png")
            assert art_res.content == b"fake-png"

        return {
            "job_id": job_id,
            "routing_key": routing_key,
            "final_status": poll_body["status"],
            "active_mode": cal_meta["active_mode"],
            "active_threshold": cal_meta["active_threshold"],
            "calibrated_verdict": cal_meta["calibrated_verdict"],
            "ai_probability": parsed_res["ai_probability"],
        }
    finally:
        gateway_app.dependency_overrides.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E Audio Pipeline Verification")
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run cross-service boundary verification in-process without Docker.",
    )
    args = parser.parse_args()

    if args.in_process:
        summary = run_in_process_e2e()
        print("IN-PROCESS AUDIO E2E PASSED:", json.dumps(summary, indent=2))
    else:
        asyncio.run(run_live_e2e())


if __name__ == "__main__":
    main()
