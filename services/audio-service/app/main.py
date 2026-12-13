"""
Audio Detection Service — FastAPI application entry point.

Startup sequence
----------------
1. AASISTDetector.load() is called (graceful — starts in degraded mode if
   weights are absent; see audio_detector.py for details).
2. A persistent aio_pika connection is opened to RabbitMQ.
3. QueueConsumer begins consuming the forensics.audio.detect queue.

Shutdown sequence
-----------------
On SIGTERM / SIGINT the asynccontextmanager yields and the RabbitMQ
connection is closed cleanly.
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import aio_pika
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse

from app.services.anomaly_detector import detect_audio_anomalies
from app.services.audio_detector import AASISTDetector
from app.services.audio_preprocessor import AudioPreprocessor
from app.services.queue_consumer import QueueConsumer
from app.services.threshold_calibrator import ThresholdCalibrator, ThresholdMode

logger = logging.getLogger(__name__)

detector = AASISTDetector()
consumer: QueueConsumer | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------
    logger.info("Audio service starting up…")

    # Load AASIST-L model (graceful — won't crash if weights are missing)
    detector.load()

    rabbitmq_url = os.getenv("RABBITMQ_URL", "amqp://guest:guest@localhost/")
    connection = await aio_pika.connect_robust(rabbitmq_url)

    global consumer
    consumer = QueueConsumer(connection, "forensics.audio.detect", detector)
    await consumer.start()

    logger.info("Audio service ready.  model_loaded=%s", detector.is_ready())
    yield

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    logger.info("Audio service shutting down…")
    await connection.close()


app = FastAPI(
    title="Audio Detection Service",
    version="1.1.0",
    description=(
        "Background worker + health endpoint for AASIST-L audio deepfake detection. "
        "Starts in degraded mode when pretrained weights are absent."
    ),
    lifespan=lifespan,
)


@app.get("/internal/health", tags=["internal"])
def health() -> Any:
    """
    Liveness + readiness probe.

    Returns HTTP 200 with {"status": "healthy"} when the model is loaded,
    or HTTP 503 with {"status": "degraded"} when weights are missing.
    """
    info = detector.health()
    status_code = 200 if info["status"] == "healthy" else 503
    return JSONResponse(content=info, status_code=status_code)


@app.get("/internal/threshold", tags=["internal"])
def threshold_config() -> Any:
    """
    Return the active ThresholdCalibrator configuration and all supported profiles.
    """
    return {
        "active": detector.threshold_info(),
        "profiles": ThresholdCalibrator.list_profiles(),
    }


@app.post("/internal/detect", tags=["internal"])
async def detect_audio_direct(
    file: UploadFile = File(...),
    threshold_mode: str | None = Query(
        default=None,
        description="Calibration operating profile: balanced, high_security, or forensic",
    ),
) -> Any:
    """Run synchronous AASIST-L inference on an uploaded audio file."""
    if not detector.is_ready():
        info = detector.health()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=info.get("error", "AASIST-L model weights are not loaded."),
        )

    if threshold_mode is not None:
        normalized_mode = threshold_mode.strip().lower()
        try:
            ThresholdMode(normalized_mode)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid threshold_mode '{threshold_mode}'. "
                    "Allowed values: ['balanced', 'forensic', 'high_security']"
                ),
            )
    else:
        normalized_mode = None

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    try:
        waveform = await asyncio.to_thread(AudioPreprocessor.process_bytes, audio_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported or unreadable audio file: {exc}",
        )

    result = await asyncio.to_thread(
        detector.predict_sync,
        waveform,
        threshold_mode=normalized_mode,
    )

    try:
        anomaly_flags = await asyncio.to_thread(
            detect_audio_anomalies, audio_bytes, result["ai_probability"]
        )
    except Exception:
        anomaly_flags = []

    return {
        **result,
        "model_name": "AASIST-L",
        "filename": file.filename or "audio.wav",
        "file_size_bytes": len(audio_bytes),
        "anomaly_flags": anomaly_flags,
    }
