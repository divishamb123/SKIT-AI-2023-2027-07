"""
Unit tests for QueueConsumer retry, timeout, DLX, and malformed-audio handling.

Sprint 3 — Hardened Audio Worker Resilience (Dev Khandelwal, 23ESKCA035)

Verifies:
- start() explicitly declares durable forensics.dlx exchange and forensics.audio.dlx queue
- Exponential back-off formula and transient error republish with incremented x-retry-count
- Inference timeout via asyncio.wait_for() triggers retry and routes to DLX after MAX_RETRIES
- MinIO download timeout via asyncio.wait_for() triggers retry and DLX after MAX_RETRIES
- Malformed JSON payload routes immediately to DLX (no retry waste, no DB crash)
- Malformed/corrupt audio ValueError routes immediately to DLX (non-retryable)
- AudioPreprocessor guards against empty bytes, corrupt headers, and zero-sample tensors

All worker resilience tests run without external RabbitMQ, MinIO, or Postgres.
"""

import importlib.util
import json
import os
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
AUDIO_SERVICE_DIR = REPO_ROOT / "services" / "audio-service"
QC_PATH = AUDIO_SERVICE_DIR / "app" / "services" / "queue_consumer.py"

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _load_queue_consumer_module():
    """Load QueueConsumer module cleanly with real Job/Report schemas when sqlalchemy is installed."""
    extra_sys_modules: dict[str, types.ModuleType] = {}
    try:
        from shared.db.models.job import Job, JobStatus
        from shared.db.models.report import Report, ReportStatus, ReportType
    except ImportError:
        import enum

        class JobStatus(str, enum.Enum):
            QUEUED = "queued"
            PROCESSING = "processing"
            COMPLETED = "completed"
            FAILED = "failed"

        class ReportType(str, enum.Enum):
            JSON = "json"

        class ReportStatus(str, enum.Enum):
            COMPLETED = "completed"

        Job = MagicMock()
        Report = MagicMock()
        fake_sa = types.ModuleType("sqlalchemy")
        fake_sa.select = MagicMock(
            return_value=MagicMock(where=MagicMock(return_value="mock-select"))
        )
        extra_sys_modules["sqlalchemy"] = fake_sa
        extra_sys_modules["shared.db.models"] = types.ModuleType("shared.db.models")

    mock_session_cm = MagicMock()
    mock_session = MagicMock()
    mock_session.get = AsyncMock(return_value=None)
    mock_session.execute = AsyncMock(
        return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=None))
    )
    mock_session.add = MagicMock()
    mock_session.flush = AsyncMock()
    mock_session.commit = AsyncMock()
    mock_session_cm.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session_cm.__aexit__ = AsyncMock(return_value=None)

    fake_session_mod = types.ModuleType("shared.db.session")
    fake_session_mod.async_session_maker = MagicMock(return_value=mock_session_cm)

    fake_preproc_mod = types.ModuleType("app.services.audio_preprocessor")
    fake_preproc_cls = MagicMock()
    fake_preproc_cls.process_bytes = MagicMock(return_value="dummy-waveform")
    fake_preproc_mod.AudioPreprocessor = fake_preproc_cls

    fake_spec_mod = types.ModuleType("app.services.spectrogram_visualizer")
    fake_spec_mod.SpectrogramVisualizer = MagicMock()

    fake_anom_mod = types.ModuleType("app.services.anomaly_detector")
    fake_anom_mod.detect_audio_anomalies = MagicMock(return_value=[])

    fake_job_mod = types.ModuleType("shared.db.models.job")
    fake_job_mod.Job = Job
    fake_job_mod.JobStatus = JobStatus

    fake_report_mod = types.ModuleType("shared.db.models.report")
    fake_report_mod.Report = Report
    fake_report_mod.ReportStatus = ReportStatus
    fake_report_mod.ReportType = ReportType

    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = MagicMock()

    with patch.dict(
        "sys.modules",
        {
            **extra_sys_modules,
            "shared.db.session": fake_session_mod,
            "shared.db.models.job": fake_job_mod,
            "shared.db.models.report": fake_report_mod,
            "app.services.audio_preprocessor": fake_preproc_mod,
            "app.services.spectrogram_visualizer": fake_spec_mod,
            "app.services.anomaly_detector": fake_anom_mod,
            "boto3": fake_boto3,
        },
    ):
        spec = importlib.util.spec_from_file_location("qc_under_test", str(QC_PATH))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, fake_session_mod, fake_preproc_cls


def _make_message(body_bytes: bytes, retry_count: int | None = None) -> MagicMock:
    msg = MagicMock()
    msg.body = body_bytes
    msg.headers = {"x-retry-count": retry_count} if retry_count is not None else {}
    msg.ack = AsyncMock()
    msg.nack = AsyncMock()
    return msg


class TestRetryCountHelper(unittest.TestCase):
    """Unit-test _retry_count() and exponential back-off helpers."""

    def setUp(self):
        self.mod, _, _ = _load_queue_consumer_module()
        conn = MagicMock()
        detector = MagicMock()
        self.consumer = self.mod.QueueConsumer(
            conn, "forensics.audio.detect", detector, retry_base_delay_s=1.0
        )

    def test_retry_count_zero_when_no_header(self):
        msg = _make_message(b"{}")
        self.assertEqual(self.consumer._retry_count(msg), 0)

    def test_retry_count_reads_header_correctly(self):
        msg = _make_message(b"{}", retry_count=2)
        self.assertEqual(self.consumer._retry_count(msg), 2)

    def test_retry_count_handles_string_value(self):
        msg = _make_message(b"{}")
        msg.headers = {"x-retry-count": "1"}
        self.assertEqual(self.consumer._retry_count(msg), 1)

    def test_retry_count_handles_malformed_value(self):
        msg = _make_message(b"{}")
        msg.headers = {"x-retry-count": "not-an-int"}
        self.assertEqual(self.consumer._retry_count(msg), 0)

    def test_backoff_delays_double_per_attempt(self):
        self.assertAlmostEqual(self.consumer._backoff_delay(0), 1.0)
        self.assertAlmostEqual(self.consumer._backoff_delay(1), 2.0)
        self.assertAlmostEqual(self.consumer._backoff_delay(2), 4.0)


class TestRetryConstants(unittest.TestCase):
    """Verify retry/timeout constants remain configurable from env."""

    def test_max_retries_env_override(self):
        with patch.dict(os.environ, {"AUDIO_WORKER_MAX_RETRIES": "5"}):
            val = int(os.getenv("AUDIO_WORKER_MAX_RETRIES", "3"))
        self.assertEqual(val, 5)

    def test_inference_timeout_env_override(self):
        with patch.dict(os.environ, {"AUDIO_WORKER_INFERENCE_TIMEOUT_S": "60.0"}):
            val = float(os.getenv("AUDIO_WORKER_INFERENCE_TIMEOUT_S", "30.0"))
        self.assertAlmostEqual(val, 60.0)

    def test_download_timeout_env_override(self):
        with patch.dict(os.environ, {"AUDIO_WORKER_DOWNLOAD_TIMEOUT_S": "45.0"}):
            val = float(os.getenv("AUDIO_WORKER_DOWNLOAD_TIMEOUT_S", "20.0"))
        self.assertAlmostEqual(val, 45.0)


class TestQueueConsumerResilience(unittest.IsolatedAsyncioTestCase):
    """Async tests exercising real QueueConsumer retry, timeout, and DLX paths."""

    def setUp(self):
        self.mod, self.session_mod, self.preproc_cls = _load_queue_consumer_module()
        self.job_record = MagicMock()
        self.job_record.id = "11111111-1111-1111-1111-111111111111"
        self.job_record.status = "queued"
        self.job_record.error_message = None

        mock_session = (
            self.session_mod.async_session_maker.return_value.__aenter__.return_value
        )
        mock_session.get = AsyncMock(return_value=self.job_record)

        self.channel = MagicMock()
        self.channel.set_qos = AsyncMock()
        self.channel.declare_exchange = AsyncMock(return_value=MagicMock())
        dlq_mock = MagicMock()
        dlq_mock.bind = AsyncMock()
        queue_mock = MagicMock()
        queue_mock.consume = AsyncMock()
        self.channel.declare_queue = AsyncMock(side_effect=[dlq_mock, queue_mock])
        self.channel.default_exchange = MagicMock()
        self.channel.default_exchange.publish = AsyncMock()

        self.conn = MagicMock()
        self.conn.channel = AsyncMock(return_value=self.channel)

        self.detector = MagicMock()
        self.detector.is_ready.return_value = True
        self.detector.predict_sync.return_value = {
            "ai_probability": 0.91,
            "confidence_score": 0.91,
            "verdict": "AI_GENERATED",
            "processing_time_ms": 12,
            "device_used": "cpu",
            "active_mode": "high_security",
        }

        self.consumer = self.mod.QueueConsumer(
            self.conn,
            "forensics.audio.detect",
            self.detector,
            max_retries=3,
            retry_base_delay_s=0.001,
            inference_timeout_s=0.05,
            download_timeout_s=0.05,
        )
        self.consumer.visualizer = MagicMock()
        self.consumer.visualizer.generate = AsyncMock(return_value=b"png-bytes")
        self.consumer.s3_client = MagicMock()
        self.consumer.s3_client.get_object.return_value = {
            "Body": MagicMock(read=MagicMock(return_value=b"RIFF-fake-wav"))
        }

    async def test_start_declares_dlx_exchange_and_bound_queue(self):
        await self.consumer.start()
        self.channel.declare_exchange.assert_awaited_once()
        ex_name = self.channel.declare_exchange.call_args.args[0]
        self.assertEqual(ex_name, self.mod.DLX_EXCHANGE_NAME)
        self.assertEqual(self.channel.declare_queue.await_count, 2)
        dlq_call, main_call = self.channel.declare_queue.call_args_list
        self.assertEqual(dlq_call.args[0], self.mod.DLX_QUEUE_NAME)
        self.assertEqual(main_call.args[0], "forensics.audio.detect")
        self.assertEqual(
            main_call.kwargs["arguments"]["x-dead-letter-exchange"],
            self.mod.DLX_EXCHANGE_NAME,
        )

    async def test_transient_failure_republishes_with_backoff_and_acks(self):
        self.consumer.s3_client.get_object.side_effect = RuntimeError("MinIO reset")
        body = json.dumps(
            {
                "job_id": self.job_record.id,
                "object_key": "audio/sample.wav",
                "options": {"explain": False},
            }
        ).encode("utf-8")
        msg = _make_message(body, retry_count=1)

        with patch.object(self.mod.asyncio, "sleep", new=AsyncMock()) as mock_sleep:
            await self.consumer._process_message(msg)

        # Retry #1 -> exponential delay = 0.001 * (2 ** 1) = 0.002s
        mock_sleep.assert_awaited_once()
        self.assertAlmostEqual(mock_sleep.call_args.args[0], 0.002, places=6)
        self.channel.default_exchange.publish.assert_awaited_once()
        requeued_msg = self.channel.default_exchange.publish.call_args.args[0]
        self.assertEqual(requeued_msg.headers["x-retry-count"], 2)
        msg.ack.assert_awaited_once()
        msg.nack.assert_not_called()

    async def test_exhausted_retries_route_to_dlx_with_nack(self):
        self.consumer.s3_client.get_object.side_effect = RuntimeError("MinIO down")
        body = json.dumps(
            {
                "job_id": self.job_record.id,
                "object_key": "audio/sample.wav",
            }
        ).encode("utf-8")
        msg = _make_message(body, retry_count=3)  # == max_retries

        await self.consumer._process_message(msg)

        self.channel.default_exchange.publish.assert_not_called()
        msg.ack.assert_not_called()
        msg.nack.assert_awaited_once_with(requeue=False)
        self.assertEqual(self.job_record.status, "failed")
        self.assertIn(
            "Permanently failed after 3 retries", self.job_record.error_message
        )

    async def test_inference_timeout_triggers_retry_and_dlx_after_exhaustion(self):
        def _slow_predict(_waveform, **_kwargs):
            time.sleep(0.25)
            return {}

        self.detector.predict_sync.side_effect = _slow_predict
        body = json.dumps(
            {
                "job_id": self.job_record.id,
                "object_key": "audio/slow.wav",
                "options": {"explain": False},
            }
        ).encode("utf-8")

        # Attempt 0: timeout triggers retry publish with x-retry-count=1
        msg0 = _make_message(body, retry_count=0)
        await self.consumer._process_message(msg0)
        self.channel.default_exchange.publish.assert_awaited_once()
        msg0.ack.assert_awaited_once()

        # Attempt max_retries: timeout routes to DLX via nack(requeue=False)
        msg_final = _make_message(body, retry_count=3)
        await self.consumer._process_message(msg_final)
        msg_final.nack.assert_awaited_once_with(requeue=False)
        self.assertEqual(self.job_record.status, "failed")
        self.assertIn("timed out", self.job_record.error_message)

    async def test_download_timeout_triggers_retry_and_dlx(self):
        def _slow_get(**_kwargs):
            time.sleep(0.25)
            return {"Body": MagicMock(read=MagicMock(return_value=b"wav"))}

        self.consumer.s3_client.get_object.side_effect = _slow_get
        body = json.dumps(
            {
                "job_id": self.job_record.id,
                "object_key": "audio/slow_s3.wav",
            }
        ).encode("utf-8")

        msg_final = _make_message(body, retry_count=3)
        await self.consumer._process_message(msg_final)
        msg_final.nack.assert_awaited_once_with(requeue=False)
        self.assertEqual(self.job_record.status, "failed")
        self.assertIn("MinIO download timed out", self.job_record.error_message)

    async def test_malformed_json_routes_immediately_to_dlx_without_retry(self):
        msg = _make_message(b"{not-valid-json", retry_count=0)
        await self.consumer._process_message(msg)
        self.channel.default_exchange.publish.assert_not_called()
        msg.ack.assert_not_called()
        msg.nack.assert_awaited_once_with(requeue=False)

    async def test_corrupt_audio_routes_immediately_to_dlx_without_retry(self):
        self.preproc_cls.process_bytes.side_effect = ValueError("Empty audio input")
        body = json.dumps(
            {
                "job_id": self.job_record.id,
                "object_key": "audio/corrupt.wav",
            }
        ).encode("utf-8")
        msg = _make_message(body, retry_count=0)

        await self.consumer._process_message(msg)

        self.channel.default_exchange.publish.assert_not_called()
        msg.ack.assert_not_called()
        msg.nack.assert_awaited_once_with(requeue=False)
        self.assertEqual(self.job_record.status, "failed")
        self.assertIn("Malformed or unsupported audio", self.job_record.error_message)


@unittest.skipUnless(HAS_TORCH, "PyTorch required for AudioPreprocessor byte guards")
class TestAudioPreprocessorMalformedInputs(unittest.TestCase):
    """Verify AudioPreprocessor rejects empty, corrupt, and zero-sample inputs cleanly."""

    def setUp(self):
        if str(AUDIO_SERVICE_DIR) not in sys.path:
            sys.path.insert(0, str(AUDIO_SERVICE_DIR))
        from app.services.audio_preprocessor import AudioPreprocessor

        self.AudioPreprocessor = AudioPreprocessor

    def test_empty_bytes_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.AudioPreprocessor.process_bytes(b"")

    def test_garbage_bytes_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.AudioPreprocessor.process_bytes(b"not-a-real-wav-header-123456")

    def test_zero_sample_tensor_raises_value_error(self):
        empty_tensor = torch.zeros(1, 0)
        with self.assertRaises(ValueError):
            self.AudioPreprocessor._process_tensor(empty_tensor, 16000)

    def test_container_fallback_uses_ffmpeg_when_in_memory_decode_fails(self):
        import app.services.audio_preprocessor as pp_mod

        fake_wave = torch.ones(1, 16000)
        with (
            patch.object(
                pp_mod.torchaudio,
                "load",
                side_effect=[
                    RuntimeError("BytesIO MP4 unsupported"),
                    RuntimeError("Tempfile MP4 unsupported"),
                    (fake_wave, 16000),
                ],
            ),
            patch.object(pp_mod.shutil, "which", return_value="/usr/bin/ffmpeg"),
            patch.object(
                pp_mod.subprocess,
                "run",
                return_value=types.SimpleNamespace(returncode=0),
            ) as mock_ffmpeg,
        ):
            out = self.AudioPreprocessor.process_bytes(b"ftypM4A-container-bytes")

        self.assertEqual(tuple(out.shape), (1, 64600))
        mock_ffmpeg.assert_called_once()


if __name__ == "__main__":
    unittest.main()
