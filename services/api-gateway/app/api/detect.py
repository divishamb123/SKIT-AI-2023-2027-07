import uuid
from typing import Any

import httpx

try:
    import magic
except ImportError:
    magic = None
import structlog
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from shared.db.models.job import Job, JobStatus, ModalityType
from shared.db.session import get_async_session

from ..core.config import settings
from ..core.limiter import limiter
from ..core.queue import queue_service
from ..core.storage import storage
from ..schemas import (
    AudioThresholdProfilesResponse,
    TextDetectionRequest,
    TextDetectionResponse,
)
from .deps import get_current_user

router = APIRouter()
logger = structlog.get_logger()

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}

# Same limit and profile names as the image service, so a queued job cannot be accepted
# here and then rejected by the worker.
MAX_IMAGE_FILE_SIZE = 15 * 1024 * 1024  # 15 MB
ALLOWED_IMAGE_PROFILES = {
    "balanced",
    "high_precision",
    "high_recall",
    "max_f1",
    "youden_j",
}


@router.post("/image", status_code=status.HTTP_202_ACCEPTED)
@limiter.limit("20/minute")
async def detect_image(
    request: Request,
    file: UploadFile = File(...),
    threshold: float | None = Query(default=None, ge=0.01, le=0.99),
    profile: str | None = Query(default=None),
    db: AsyncSession = Depends(get_async_session),
    current_user: dict[str, Any] = Depends(get_current_user),
):
    if profile is not None:
        profile = profile.strip().lower()
        if profile not in ALLOWED_IMAGE_PROFILES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Unknown profile '{profile}'. "
                    f"Allowed values: {sorted(ALLOWED_IMAGE_PROFILES)}"
                ),
            )

    # 1. Validate file size
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(file_bytes) > MAX_IMAGE_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Max size is {MAX_IMAGE_FILE_SIZE // 1024 // 1024} MB.",
        )

    # 2. Validate MIME type using python-magic with content-type fallback
    if magic is not None:
        mime_type = magic.from_buffer(file_bytes, mime=True)
    else:
        mime_type = file.content_type or "image/png"
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{mime_type}'. Allowed: {', '.join(ALLOWED_MIME_TYPES)}",
        )

    # 3. Generate UUID-based MinIO object key
    object_key = f"{uuid.uuid4()}-{file.filename}"

    # 4. Upload to MinIO (if fails, DB record is NOT created)
    try:
        await storage.upload_file(object_key, file_bytes, mime_type)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload file to storage.",
        )

    # 5. Create Database Job Record
    new_job = Job(
        user_id=uuid.UUID(current_user["sub"]),
        status=JobStatus.QUEUED,
        modality=ModalityType.IMAGE,
        input_type="file",
        input_object_key=object_key,
        file_name=file.filename,
        file_size_bytes=len(file_bytes),
        file_mime_type=mime_type,
    )
    db.add(new_job)
    await db.commit()
    await db.refresh(new_job)

    # 6. Publish to RabbitMQ
    message_payload = {
        "job_id": str(new_job.id),
        "object_key": object_key,
        "modality": "image",
        **_build_image_query_params(threshold, profile),
    }

    try:
        await queue_service.publish_message(
            settings.QUEUE_IMAGE_DETECTION, message_payload
        )
    except Exception as e:
        # If RabbitMQ fails, mark job as FAILED and store error
        new_job.status = JobStatus.FAILED
        new_job.error_message = f"Queue publish failed: {e!s}"
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to queue job for processing.",
        )

    return {
        "job_id": new_job.id,
        "status": new_job.status,
        "message": "Image successfully uploaded and queued for detection.",
    }


ALLOWED_AUDIO_MIME_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/flac",
    "audio/ogg",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/m4a",
    "audio/aac",
    "audio/webm",
}

ALLOWED_AUDIO_THRESHOLD_MODES = {"balanced", "high_security", "forensic"}

AUDIO_THRESHOLD_PROFILES = {
    "balanced": {
        "mode": "balanced",
        "threshold": 1.7633,
        "description": ("Both error rates equal on ASVspoof 2019. " "Default."),
        "target_metric": (
            "EER = 0.992% (FAR = 0.991%, FRR = 0.993%, Acc = 99.01%) "
            "on ASVspoof 2019 LA eval (71,237 samples)"
        ),
    },
    "high_security": {
        "mode": "high_security",
        "threshold": 2.4,
        "description": (
            "Misses fewer fake voices, " "but marks more real voices as fake."
        ),
        "target_metric": (
            "Measured FAR = 0.625%, FRR = 1.740%, Spoof F1 = 0.9959 "
            "on ASVspoof 2019 LA eval"
        ),
    },
    "forensic": {
        "mode": "forensic",
        "threshold": 0.8,
        "description": (
            "Marks fewer real voices as fake, " "but misses more fake voices."
        ),
        "target_metric": (
            "Measured FRR = 0.462%, FAR = 2.450%, Acc = 97.76% "
            "on ASVspoof 2019 LA eval"
        ),
    },
}


@router.get("/audio/thresholds", response_model=AudioThresholdProfilesResponse)
async def get_audio_thresholds():
    """Return available AASIST-L audio calibration threshold operating profiles."""
    default_mode = settings.AUDIO_DEFAULT_THRESHOLD_MODE.strip().lower()
    if default_mode not in ALLOWED_AUDIO_THRESHOLD_MODES:
        default_mode = "balanced"
    return {
        "default_mode": default_mode,
        "temperature": 1.5,
        "eer_reference": {
            "eer_percent": 0.992,
            "eer_threshold": 1.7633,
            "total_samples": 71237,
            "dataset": "ASVspoof 2019 LA eval",
        },
        "profiles": AUDIO_THRESHOLD_PROFILES,
    }


def _validate_audio_mode_and_file(
    threshold_mode: str | None,
    file_bytes: bytes,
    filename: str | None,
    content_type: str | None,
) -> tuple[str, str]:
    """Validate audio threshold_mode, byte budget, and normalized MIME type."""
    selected_mode = (
        (threshold_mode or settings.AUDIO_DEFAULT_THRESHOLD_MODE).strip().lower()
    )
    if selected_mode not in ALLOWED_AUDIO_THRESHOLD_MODES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Invalid threshold_mode '{selected_mode}'. "
                f"Allowed values: {sorted(ALLOWED_AUDIO_THRESHOLD_MODES)}"
            ),
        )

    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Max size is {MAX_FILE_SIZE / 1024 / 1024} MB.",
        )

    if magic is not None:
        mime_type = magic.from_buffer(file_bytes, mime=True)
    else:
        mime_type = content_type or "audio/wav"

    ext = ""
    if filename and "." in filename:
        ext = "." + filename.rsplit(".", 1)[-1].lower()
    if mime_type == "video/mp4" and ext == ".m4a":
        mime_type = "audio/mp4"

    if mime_type not in ALLOWED_AUDIO_MIME_TYPES and not mime_type.startswith("audio/"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{mime_type}'. Allowed audio formats only.",
        )
    return selected_mode, mime_type


async def _proxy_audio_service(
    method: str,
    path: str,
    *,
    timeout_s: float = 30.0,
    params: dict[str, Any] | None = None,
    files: Any = None,
    allow_503_body: bool = False,
) -> Any:
    """Forward a request to audio-service with uniform error mapping."""
    from fastapi.responses import JSONResponse

    target_url = f"{settings.AUDIO_SERVICE_URL.rstrip('/')}{path}"
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        try:
            resp = await client.request(method, target_url, params=params, files=files)
            if (
                allow_503_body
                and resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            ):
                try:
                    return JSONResponse(content=resp.json(), status_code=503)
                except Exception:
                    pass
            if resp.status_code >= 400:
                try:
                    error_detail = resp.json().get("detail", resp.text)
                except Exception:
                    error_detail = resp.text
                raise HTTPException(status_code=resp.status_code, detail=error_detail)
            return resp.json()
        except HTTPException:
            raise
        except httpx.RequestError as exc:
            logger.error("audio_service_unavailable", error=str(exc), url=target_url)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Audio detection service unavailable: {exc}",
            )
        except Exception as exc:
            logger.error("audio_detection_proxy_error", error=str(exc))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process audio detection: {exc}",
            )


@router.get("/audio/health")
@limiter.limit("60/minute")
async def get_audio_service_health(request: Request):
    """Proxy live AASIST-L readiness and threshold status from audio-service."""
    return await _proxy_audio_service(
        "GET", "/internal/health", timeout_s=10.0, allow_503_body=True
    )


@router.post("/audio/direct")
@limiter.limit("20/minute")
async def detect_audio_direct(
    request: Request,
    file: UploadFile = File(...),
    threshold_mode: str | None = Query(
        default=None,
        description="Calibration operating profile: balanced, high_security, or forensic",
    ),
):
    """Synchronously analyze an uploaded audio file via audio-service."""
    file_bytes = await file.read()
    selected_mode, mime_type = _validate_audio_mode_and_file(
        threshold_mode, file_bytes, file.filename, file.content_type
    )
    return await _proxy_audio_service(
        "POST",
        "/internal/detect",
        timeout_s=60.0,
        params={"threshold_mode": selected_mode},
        files={"file": (file.filename or "audio.wav", file_bytes, mime_type)},
    )


@router.post("/audio", status_code=status.HTTP_202_ACCEPTED)
@limiter.limit("20/minute")
async def detect_audio(
    request: Request,
    file: UploadFile = File(...),
    threshold_mode: str | None = Query(
        default=None,
        description="Calibration operating profile: balanced, high_security, or forensic",
    ),
    db: AsyncSession = Depends(get_async_session),
    current_user: dict[str, Any] = Depends(get_current_user),
):
    # 1. Read + validate file size, threshold_mode, and MIME type
    file_bytes = await file.read()
    selected_mode, mime_type = _validate_audio_mode_and_file(
        threshold_mode, file_bytes, file.filename, file.content_type
    )

    # 3. Generate UUID-based MinIO object key
    object_key = f"{uuid.uuid4()}-{file.filename}"

    # 4. Upload to MinIO
    try:
        await storage.upload_file(object_key, file_bytes, mime_type)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload file to storage.",
        )

    # 5. Create Database Job Record
    new_job = Job(
        user_id=uuid.UUID(current_user["sub"]),
        status=JobStatus.QUEUED,
        modality=ModalityType.AUDIO,
        input_type="file",
        input_object_key=object_key,
        file_name=file.filename,
        file_size_bytes=len(file_bytes),
        file_mime_type=mime_type,
    )
    db.add(new_job)
    await db.commit()
    await db.refresh(new_job)

    # 6. Publish to RabbitMQ (including selected threshold calibration profile)
    message_payload = {
        "job_id": str(new_job.id),
        "object_key": object_key,
        "modality": "audio",
        "options": {
            "threshold_mode": selected_mode,
        },
    }

    try:
        await queue_service.publish_message(
            settings.QUEUE_AUDIO_DETECTION, message_payload
        )
    except Exception as e:
        new_job.status = JobStatus.FAILED
        new_job.error_message = f"Queue publish failed: {e!s}"
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to queue job for processing.",
        )

    return {
        "job_id": new_job.id,
        "status": new_job.status,
        "threshold_mode": selected_mode,
        "message": "Audio successfully uploaded and queued for detection.",
    }


@router.get("/text/health")
@limiter.limit("60/minute")
async def get_text_service_health(request: Request):
    """Readiness of the text model, passed on from text-service."""
    from fastapi.responses import JSONResponse

    target_url = f"{settings.TEXT_SERVICE_URL.rstrip('/')}/health"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(target_url)
        return JSONResponse(content=resp.json(), status_code=resp.status_code)
    except (httpx.RequestError, ValueError) as exc:
        logger.error("text_service_unavailable", error=str(exc), url=target_url)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Text detection service unavailable.",
        )


@router.post("/text", response_model=TextDetectionResponse)
@limiter.limit("30/minute")
async def detect_text(
    request: Request,
    payload: TextDetectionRequest,
):
    if not payload.text or not payload.text.strip():
        logger.warning("empty_text_detection_request")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text cannot be empty.",
        )

    target_url = f"{settings.TEXT_SERVICE_URL.rstrip('/')}/detect"
    logger.info(
        "proxying_text_detection",
        target_url=target_url,
        text_len=len(payload.text),
    )

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            resp = await client.post(target_url, json={"text": payload.text})
            if resp.status_code >= 400:
                try:
                    error_detail = resp.json().get("detail", resp.text)
                except Exception:
                    error_detail = resp.text
                raise HTTPException(status_code=resp.status_code, detail=error_detail)

            result = resp.json()
            return TextDetectionResponse(**result)
        except HTTPException:
            raise
        except httpx.RequestError as exc:
            logger.error("text_service_unavailable", error=str(exc), url=target_url)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Text detection service unavailable: {exc}",
            )
        except Exception as exc:
            logger.error("text_detection_proxy_error", error=str(exc))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process text detection: {exc}",
            )


def _build_image_query_params(
    threshold: float | None, profile: str | None
) -> dict[str, Any]:
    """Build non-null threshold and profile query params for image-service forwarding."""
    params: dict[str, Any] = {}
    if threshold is not None:
        params["threshold"] = threshold
    if profile is not None:
        params["profile"] = profile
    return params


async def _proxy_image_service(
    method: str,
    path: str,
    *,
    timeout_s: float = 30.0,
    params: dict[str, Any] | None = None,
    files: Any = None,
    json_payload: dict[str, Any] | None = None,
    log_event: str = "image_detection_proxy_error",
) -> Any:
    """Forward a request to the image-service microservice with uniform error mapping."""
    target_url = f"{settings.IMAGE_SERVICE_URL.rstrip('/')}{path}"
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        try:
            resp = await client.request(
                method,
                target_url,
                params=params or None,
                files=files,
                json=json_payload,
            )
            if resp.status_code >= 400:
                try:
                    error_detail = resp.json().get("detail", resp.text)
                except Exception:
                    error_detail = resp.text
                raise HTTPException(status_code=resp.status_code, detail=error_detail)
            return resp.json()
        except HTTPException:
            raise
        except httpx.RequestError as exc:
            logger.error("image_service_unavailable", error=str(exc), url=target_url)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Image detection service unavailable: {exc}",
            )
        except Exception as exc:
            logger.error(log_event, error=str(exc))
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process image detection: {exc}",
            )


@router.get("/image/profiles")
@limiter.limit("60/minute")
async def get_image_threshold_profiles(request: Request):
    """Proxy calibrated operational threshold profiles from the image microservice."""
    return await _proxy_image_service(
        "GET",
        "/api/detect/image/profiles",
        timeout_s=15.0,
        log_event="image_profiles_proxy_error",
    )


@router.post("/image/direct")
@limiter.limit("30/minute")
async def detect_image_direct(
    request: Request,
    file: UploadFile = File(...),
    threshold: float | None = Query(default=None, ge=0.01, le=0.99),
    profile: str | None = Query(default=None),
):
    content = await file.read()
    files = {"file": (file.filename, content, file.content_type or "image/png")}
    params = _build_image_query_params(threshold, profile)
    return await _proxy_image_service(
        "POST",
        "/api/detect/image",
        timeout_s=30.0,
        params=params,
        files=files,
        log_event="image_detection_proxy_error",
    )


@router.post("/image/direct-batch")
@limiter.limit("20/minute")
async def detect_image_batch_direct(
    request: Request,
    files: list[UploadFile] = File(...),
    threshold: float | None = Query(default=None, ge=0.01, le=0.99),
    profile: str | None = Query(default=None),
):
    multipart_files = []
    for f in files:
        data = await f.read()
        multipart_files.append(
            ("files", (f.filename, data, f.content_type or "image/png"))
        )
    params = _build_image_query_params(threshold, profile)
    return await _proxy_image_service(
        "POST",
        "/api/detect/image/batch",
        timeout_s=180.0,
        params=params,
        files=multipart_files,
        log_event="image_batch_proxy_error",
    )


@router.post("/image/direct-base64")
@limiter.limit("30/minute")
async def detect_image_base64_direct(
    request: Request,
    payload: dict[str, Any],
    threshold: float | None = Query(default=None, ge=0.01, le=0.99),
    profile: str | None = Query(default=None),
):
    params = _build_image_query_params(threshold, profile)
    return await _proxy_image_service(
        "POST",
        "/api/detect/image/base64",
        timeout_s=30.0,
        params=params,
        json_payload=payload,
        log_event="image_base64_proxy_error",
    )
