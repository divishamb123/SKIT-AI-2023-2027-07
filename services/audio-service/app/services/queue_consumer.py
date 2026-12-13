"""
QueueConsumer — background worker for audio jobs
=================================================
Consumes AASIST-L inference requests from the forensics.audio.detect queue.

Retry / timeout policy (Sprint 2 — Baseline Detection Services)
----------------------------------------------------------------
• Per-job retry:  each message carries an x-retry-count header.
  Up to MAX_RETRIES (3) transient failures are retried with
  exponential back-off (1 s → 2 s → 4 s) before the job is
  permanently marked FAILED.

• Inference timeout: predict_sync is given INFERENCE_TIMEOUT_S (30 s)
  inside asyncio.wait_for().  If it exceeds the budget the job is
  retried with exponential back-off and permanently marked FAILED +
  routed to DLX once retries are exhausted.

• MinIO download timeout: boto3 get_object is wrapped in
  asyncio.wait_for() with DOWNLOAD_TIMEOUT_S (20 s).

• Dead-letter: messages that exhaust all retries or fail with
  non-retryable errors (malformed JSON / corrupt audio bytes) are
  explicitly nack'd with requeue=False so RabbitMQ routes them to
  forensics.dlx (bound to forensics.audio.dlx in start()).
"""

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

import aio_pika
import boto3
from aio_pika import IncomingMessage
from sqlalchemy import select

from shared.db.models.job import Job, JobStatus
from shared.db.models.report import Report, ReportStatus, ReportType
from shared.db.session import async_session_maker

from app.services.anomaly_detector import detect_audio_anomalies
from app.services.audio_preprocessor import AudioPreprocessor
from app.services.spectrogram_visualizer import SpectrogramVisualizer

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Retry / timeout / DLX constants — read from env so they can be
# overridden in docker-compose.yml without rebuilding the image.
# ------------------------------------------------------------------
MAX_RETRIES: int = int(os.getenv("AUDIO_WORKER_MAX_RETRIES", "3"))
RETRY_BASE_DELAY_S: float = float(os.getenv("AUDIO_WORKER_RETRY_BASE_DELAY_S", "1.0"))
INFERENCE_TIMEOUT_S: float = float(
    os.getenv("AUDIO_WORKER_INFERENCE_TIMEOUT_S", "30.0")
)
DOWNLOAD_TIMEOUT_S: float = float(os.getenv("AUDIO_WORKER_DOWNLOAD_TIMEOUT_S", "20.0"))
DLX_EXCHANGE_NAME: str = os.getenv("AUDIO_WORKER_DLX_EXCHANGE", "forensics.dlx")
DLX_QUEUE_NAME: str = os.getenv("AUDIO_WORKER_DLX_QUEUE", "forensics.audio.dlx")
DLX_ROUTING_KEY: str = os.getenv("AUDIO_WORKER_DLX_ROUTING_KEY", "dlx.failed")


class NonRetryableAudioError(Exception):
    """Raised on permanent payload/audio failures that should route directly to DLX."""


class QueueConsumer:
    def __init__(
        self,
        connection: aio_pika.RobustConnection,
        queue_name: str,
        detector: Any,
        *,
        max_retries: int | None = None,
        retry_base_delay_s: float | None = None,
        inference_timeout_s: float | None = None,
        download_timeout_s: float | None = None,
    ):
        self._connection = connection
        self._queue_name = queue_name
        self._detector = detector
        self.max_retries = max_retries if max_retries is not None else MAX_RETRIES
        self.retry_base_delay_s = (
            retry_base_delay_s if retry_base_delay_s is not None else RETRY_BASE_DELAY_S
        )
        self.inference_timeout_s = (
            inference_timeout_s
            if inference_timeout_s is not None
            else INFERENCE_TIMEOUT_S
        )
        self.download_timeout_s = (
            download_timeout_s if download_timeout_s is not None else DOWNLOAD_TIMEOUT_S
        )
        self.s3_client = boto3.client(
            "s3",
            endpoint_url=os.getenv("MINIO_ENDPOINT", "http://minio:9000"),
            aws_access_key_id=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
            aws_secret_access_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        )
        self.bucket = os.getenv("MINIO_BUCKET", "forensics-uploads")
        self.visualizer = SpectrogramVisualizer()

    async def start(self) -> None:
        channel = await self._connection.channel()
        await channel.set_qos(prefetch_count=1)

        dlx = await channel.declare_exchange(
            DLX_EXCHANGE_NAME,
            aio_pika.ExchangeType.DIRECT,
            durable=True,
        )
        dlq = await channel.declare_queue(DLX_QUEUE_NAME, durable=True)
        await dlq.bind(dlx, routing_key=DLX_ROUTING_KEY)

        queue = await channel.declare_queue(
            self._queue_name,
            durable=True,
            arguments={
                "x-dead-letter-exchange": DLX_EXCHANGE_NAME,
                "x-dead-letter-routing-key": DLX_ROUTING_KEY,
            },
        )
        logger.info("Consuming from %s (dlx=%s)", self._queue_name, DLX_EXCHANGE_NAME)
        await queue.consume(self._process_message)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _retry_count(self, message: IncomingMessage) -> int:
        """Return how many times this message has been retried so far."""
        raw = (message.headers or {}).get("x-retry-count", 0)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0

    def _backoff_delay(self, retry_count: int) -> float:
        """Compute exponential back-off delay in seconds for the current attempt."""
        return self.retry_base_delay_s * (2**retry_count)

    @staticmethod
    def _resolve_job_key(job_id: str) -> uuid.UUID | str | None:
        """Convert valid UUID strings to uuid.UUID; reject empty/poison ids."""
        if not job_id or job_id == "unknown":
            return None
        try:
            return uuid.UUID(str(job_id))
        except ValueError:
            return str(job_id)

    async def _mark_failed(self, job_id: str, reason: str) -> None:
        """Persist FAILED status to the database when a valid job_id was parsed."""
        job_key = self._resolve_job_key(job_id)
        if job_key is None:
            logger.error(
                "Poison audio message failed without job_id (skipping DB update): %s",
                reason,
            )
            return

        async with async_session_maker() as session:
            job = await session.get(Job, job_key)
            if job:
                job.status = JobStatus.FAILED
                job.error_message = reason
                job.completed_at = datetime.now(timezone.utc)
                await session.commit()
        logger.error("Audio job %s permanently failed: %s", job_id, reason)

    async def _download_audio(self, object_key: str) -> bytes:
        """Download audio bytes from MinIO with a configurable timeout."""
        loop = asyncio.get_running_loop()

        def _get():
            return self.s3_client.get_object(Bucket=self.bucket, Key=object_key)[
                "Body"
            ].read()

        return await asyncio.wait_for(
            loop.run_in_executor(None, _get),
            timeout=self.download_timeout_s,
        )

    async def _run_inference(
        self, waveform: Any, threshold_mode: str | None = None
    ) -> dict:
        """Run AASIST-L inference with a configurable per-job timeout."""
        if threshold_mode is not None:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self._detector.predict_sync,
                    waveform,
                    threshold_mode=threshold_mode,
                ),
                timeout=self.inference_timeout_s,
            )
        return await asyncio.wait_for(
            asyncio.to_thread(self._detector.predict_sync, waveform),
            timeout=self.inference_timeout_s,
        )

    async def _dead_letter(
        self, message: IncomingMessage, job_id: str, reason: str
    ) -> None:
        """Mark job FAILED in DB and nack without requeue so RabbitMQ routes to DLX."""
        await self._mark_failed(job_id, reason)
        await message.nack(requeue=False)
        logger.warning("Audio job %s routed to DLX (%s).", job_id, DLX_EXCHANGE_NAME)

    # ------------------------------------------------------------------
    # Main message handler
    # ------------------------------------------------------------------

    async def _process_message(self, message: IncomingMessage) -> None:
        retry_count = self._retry_count(message)
        payload: dict = {}
        job_id: str = "unknown"

        try:
            try:
                payload = json.loads(message.body.decode("utf-8"))
                job_id = str(payload["job_id"])
                object_key = str(payload["object_key"])
            except Exception as parse_exc:
                raise NonRetryableAudioError(
                    f"Malformed job payload: {parse_exc}"
                ) from parse_exc

            logger.info(
                "Processing audio job %s (attempt %d/%d)",
                job_id,
                retry_count + 1,
                self.max_retries + 1,
            )

            # ----------------------------------------------------------
            # Guard: degraded mode — model weights not loaded
            # ----------------------------------------------------------
            if not self._detector.is_ready():
                degraded_reason = self._detector.health().get(
                    "error", "Model not loaded."
                )
                logger.error(
                    "Audio job %s rejected — detector not ready: %s",
                    job_id,
                    degraded_reason,
                )
                await self._dead_letter(
                    message, job_id, f"Model unavailable: {degraded_reason}"
                )
                return

            # ----------------------------------------------------------
            # Mark job as processing
            # ----------------------------------------------------------
            job_key = self._resolve_job_key(job_id)
            async with async_session_maker() as session:
                job = await session.get(Job, job_key) if job_key is not None else None
                if job:
                    job.status = JobStatus.PROCESSING
                    job.retry_count = retry_count
                    job.started_at = datetime.now(timezone.utc)
                    await session.commit()

            # ----------------------------------------------------------
            # Download audio from MinIO (with timeout)
            # ----------------------------------------------------------
            try:
                audio_bytes = await self._download_audio(object_key)
            except asyncio.TimeoutError as dl_exc:
                raise RuntimeError(
                    f"MinIO download timed out after {self.download_timeout_s}s "
                    f"for key {object_key!r}"
                ) from dl_exc

            # ----------------------------------------------------------
            # Preprocess waveform (corrupt/empty audio is non-retryable)
            # ----------------------------------------------------------
            try:
                waveform = await asyncio.to_thread(
                    AudioPreprocessor.process_bytes, audio_bytes
                )
            except ValueError as prep_exc:
                raise NonRetryableAudioError(
                    f"Malformed or unsupported audio input: {prep_exc}"
                ) from prep_exc

            # ----------------------------------------------------------
            # Run AASIST-L inference (with timeout & threshold profile)
            # ----------------------------------------------------------
            options = payload.get("options") or {}
            threshold_mode = options.get("threshold_mode")
            try:
                result = await self._run_inference(
                    waveform, threshold_mode=threshold_mode
                )
            except asyncio.TimeoutError as inf_exc:
                raise RuntimeError(
                    f"AASIST-L inference timed out after {self.inference_timeout_s}s "
                    f"for job {job_id}"
                ) from inf_exc
            except ValueError as mode_exc:
                raise NonRetryableAudioError(
                    f"Invalid inference option: {mode_exc}"
                ) from mode_exc

            ai_prob = result["ai_probability"]

            # ----------------------------------------------------------
            # Spectrogram / anomaly explanation
            # ----------------------------------------------------------
            spectrogram_key = None
            flags = []
            if options.get("explain", True):
                spec_bytes = await self.visualizer.generate(audio_bytes, ai_prob)
                spectrogram_key = f"spectrograms/{job_id}/melspec.png"
                self.s3_client.put_object(
                    Bucket=self.bucket,
                    Key=spectrogram_key,
                    Body=spec_bytes,
                    ContentType="image/png",
                )
                flags = await asyncio.to_thread(
                    detect_audio_anomalies, audio_bytes, ai_prob
                )

            # ----------------------------------------------------------
            # Persist detection telemetry + Report + mark job completed
            # ----------------------------------------------------------
            calibration_meta = {
                "active_mode": result.get("active_mode"),
                "active_threshold": result.get("active_threshold"),
                "calibrated_verdict": result.get("calibrated_verdict"),
                "calibrated_probability": result.get("calibrated_probability"),
                "confidence_tier": result.get("confidence_tier"),
                "raw_score": result.get("raw_score"),
            }
            summary_payload = {
                "modality": "audio",
                "verdict": result["verdict"],
                "ai_probability": result["ai_probability"],
                "confidence_score": result["confidence_score"],
                "model_name": "AASIST-L",
                "processing_time_ms": result["processing_time_ms"],
                "device_used": result["device_used"],
                "calibration": calibration_meta,
                "anomaly_flags": flags,
                "spectrogram_object_key": spectrogram_key,
            }
            async with async_session_maker() as session:
                job = await session.get(Job, job_key) if job_key is not None else None
                if job:
                    existing_stmt = select(Report).where(
                        Report.job_id == job.id,
                        Report.report_type == ReportType.JSON,
                    )
                    existing_res = await session.execute(existing_stmt)
                    report = existing_res.scalar_one_or_none()
                    if report is None:
                        report = Report(
                            job_id=job.id,
                            report_type=ReportType.JSON,
                            status=ReportStatus.COMPLETED,
                            minio_object_key=spectrogram_key,
                            generation_time_ms=int(result["processing_time_ms"]),
                            generated_at=datetime.now(timezone.utc),
                        )
                        session.add(report)
                    else:
                        report.status = ReportStatus.COMPLETED
                        report.minio_object_key = spectrogram_key
                        report.generation_time_ms = int(result["processing_time_ms"])
                        report.generated_at = datetime.now(timezone.utc)

                    job.status = JobStatus.COMPLETED
                    job.completed_at = datetime.now(timezone.utc)
                    job.error_message = json.dumps(summary_payload)
                    await session.commit()

            await message.ack()
            logger.info(
                "Audio job %s completed (mode=%s, verdict=%s).",
                job_id,
                result.get("active_mode", "default"),
                result.get("verdict"),
            )

        except NonRetryableAudioError as perm_exc:
            logger.error("Audio job %s failed permanently: %s", job_id, perm_exc)
            await self._dead_letter(message, job_id, str(perm_exc))

        except Exception as exc:
            logger.warning(
                "Audio job %s failed on attempt %d: %s",
                job_id,
                retry_count + 1,
                exc,
            )

            if retry_count < self.max_retries:
                delay = self._backoff_delay(retry_count)
                logger.info(
                    "Retrying audio job %s in %.1fs (attempt %d/%d)…",
                    job_id,
                    delay,
                    retry_count + 1,
                    self.max_retries,
                )
                await asyncio.sleep(delay)

                channel = await self._connection.channel()
                await channel.default_exchange.publish(
                    aio_pika.Message(
                        body=message.body,
                        headers={
                            **(message.headers or {}),
                            "x-retry-count": retry_count + 1,
                        },
                        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                    ),
                    routing_key=self._queue_name,
                )
                await message.ack()
                logger.info(
                    "Audio job %s requeued (retry %d).", job_id, retry_count + 1
                )
            else:
                await self._dead_letter(
                    message,
                    job_id,
                    f"Permanently failed after {self.max_retries} retries. "
                    f"Last error: {exc}",
                )
