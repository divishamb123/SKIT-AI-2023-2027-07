"""
api.py — FastAPI Router for Image Detection Service

Production REST API endpoints for single and batched image forensic analysis.
"""

import base64
import os
from typing import List, Optional, Tuple
import uuid

from fastapi import APIRouter, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse
from PIL import Image

from src.image_detector.config import (
    CALIBRATED_PROFILES,
    DEFAULT_PROFILE,
    OPTIMIZED_TEMPERATURE,
)
from src.image_detector.preprocessing import (
    CorruptedImageError,
    EmptyImageError,
    UnsupportedFormatError,
)
from src.image_detector.schemas import (
    APIErrorResponse,
    BatchBase64Payload,
    BatchImageDetectionAPIResponse,
    ErrorDetail,
    ImageBase64Payload,
    ImageDetectionAPIResponse,
    ServiceInfo,
    ThresholdProfileInfo,
    ThresholdProfilesResponse,
)
from src.image_detector.service import ImageDetectionService

router = APIRouter(prefix="/api/detect/image", tags=["Image Detection"])

# --------------------------------------------------------------------------
# Validation Constants
# --------------------------------------------------------------------------
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_BATCH_SIZE = 32  # Dynamic chunking and maximum batch ceiling B <= 32
ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/webp"}
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MIN_DIMENSION = 16
MAX_DIMENSION = 8192

# Singleton service instance
_service: ImageDetectionService | None = None


def get_service() -> ImageDetectionService:
    """Lazy loader for shared inference service instance."""
    global _service
    if _service is None:
        _service = ImageDetectionService()
    return _service


# --------------------------------------------------------------------------
# Validation Helpers
# --------------------------------------------------------------------------
def verify_magic_bytes(header: bytes) -> str:
    """Inspects leading binary bytes to ensure format integrity."""
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "image/webp"
    return "unknown"


def validate_image_payload(
    file_bytes: bytes,
    filename: str,
    declared_content_type: str | None = None,
) -> Tuple[int, int]:
    """
    Executes strict multi-tier validation on uploaded image payload:
    1. Size boundary checks (0 bytes to 15 MB).
    2. Extension and declared MIME sanity.
    3. Deep magic bytes verification.
    4. Dimension sanity checks (16x16 to 8192x8192).
    """
    # Tier 1: Empty payload check
    if not file_bytes or len(file_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=APIErrorResponse(
                error_code="EMPTY_PAYLOAD",
                message="Uploaded image payload is empty (0 bytes).",
                details=[ErrorDetail(field="file", issue="File contains 0 bytes.")],
            ).model_dump(),
        )

    # Tier 2: File size boundary check
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=APIErrorResponse(
                error_code="PAYLOAD_TOO_LARGE",
                message=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
                details=[
                    ErrorDetail(
                        field="file",
                        issue=f"Received {len(file_bytes)} bytes; max is {MAX_FILE_SIZE_BYTES} bytes.",
                    )
                ],
            ).model_dump(),
        )

    # Tier 3: Filename extension check
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=APIErrorResponse(
                error_code="UNSUPPORTED_EXTENSION",
                message=f"File extension '{ext}' is unsupported.",
                details=[
                    ErrorDetail(
                        field="filename",
                        issue=f"Allowed extensions: {sorted(list(ALLOWED_EXTENSIONS))}",
                    )
                ],
            ).model_dump(),
        )

    # Tier 4: Magic bytes verification (guards against spoofed extension)
    detected_mime = verify_magic_bytes(file_bytes[:16])
    if detected_mime not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=APIErrorResponse(
                error_code="INVALID_MAGIC_BYTES",
                message=f"Image binary header is invalid or unsupported ({detected_mime}).",
                details=[
                    ErrorDetail(
                        field="file",
                        issue=f"Detected MIME '{detected_mime}' not in allowed set: {sorted(list(ALLOWED_MIME_TYPES))}",
                    )
                ],
            ).model_dump(),
        )

    # Tier 5: Dimension bounds verification
    import io

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            w, h = img.size
            if w < MIN_DIMENSION or h < MIN_DIMENSION:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=APIErrorResponse(
                        error_code="DIMENSION_TOO_SMALL",
                        message=f"Image resolution ({w}x{h}) is below minimum allowed ({MIN_DIMENSION}x{MIN_DIMENSION}).",
                        details=[
                            ErrorDetail(
                                field="dimensions",
                                issue=f"Minimum resolution is {MIN_DIMENSION}x{MIN_DIMENSION} px.",
                            )
                        ],
                    ).model_dump(),
                )
            if w > MAX_DIMENSION or h > MAX_DIMENSION:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=APIErrorResponse(
                        error_code="DIMENSION_TOO_LARGE",
                        message=f"Image resolution ({w}x{h}) exceeds maximum allowed ({MAX_DIMENSION}x{MAX_DIMENSION}).",
                        details=[
                            ErrorDetail(
                                field="dimensions",
                                issue=f"Maximum resolution is {MAX_DIMENSION}x{MAX_DIMENSION} px.",
                            )
                        ],
                    ).model_dump(),
                )
            return w, h
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=APIErrorResponse(
                error_code="CORRUPTED_IMAGE",
                message=f"Failed to decode image structure: {e!s}",
                details=[
                    ErrorDetail(
                        field="file", issue="Image stream is corrupted or truncated."
                    )
                ],
            ).model_dump(),
        ) from e


# --------------------------------------------------------------------------
# Calibrated Threshold Profiles Endpoint
# --------------------------------------------------------------------------
@router.get(
    "/profiles",
    response_model=ThresholdProfilesResponse,
    status_code=status.HTTP_200_OK,
    summary="List Calibrated Threshold Operating Profiles",
)
async def get_threshold_profiles() -> JSONResponse:
    """
    Retrieves all calibrated operational decision boundary profiles,
    their optimal thresholds tau*, target optimization objectives,
    expected error rates, and temperature scaling parameters.
    """
    profiles_dict = {}
    for key, val in CALIBRATED_PROFILES.items():
        profiles_dict[key] = ThresholdProfileInfo(
            profile_name=key,
            name=val["name"],
            optimal_threshold=val["threshold"],
            target_objective=val["target"],
            description=val["description"],
            expected_fpr=val["expected_fpr"],
            expected_fnr=val["expected_fnr"],
        )

    resp = ThresholdProfilesResponse(
        profiles=profiles_dict,
        default_profile=DEFAULT_PROFILE,
        optimal_temperature=OPTIMIZED_TEMPERATURE,
    )
    return JSONResponse(status_code=status.HTTP_200_OK, content=resp.model_dump())


# --------------------------------------------------------------------------
# Single Image Detection Endpoints
# --------------------------------------------------------------------------
@router.post(
    "",
    response_model=ImageDetectionAPIResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {"model": APIErrorResponse, "description": "Empty image payload"},
        413: {"model": APIErrorResponse, "description": "Payload exceeds 15 MB limit"},
        415: {"model": APIErrorResponse, "description": "Unsupported format or MIME"},
        422: {
            "model": APIErrorResponse,
            "description": "Corrupted or invalid dimensions",
        },
    },
)
async def detect_image(
    file: UploadFile = File(
        ..., description="Multipart image upload (PNG, JPEG, WEBP)"
    ),
    threshold: Optional[float] = Query(
        None,
        ge=0.01,
        le=0.99,
        description="Optional custom decision threshold tau in [0.01, 0.99]",
    ),
    profile: Optional[str] = Query(
        None,
        description="Optional calibrated profile name (balanced, high_precision, high_recall, max_f1, youden_j)",
    ),
) -> JSONResponse:
    """
    Execute image detection inference on a multipart form-data upload.
    Strictly validates MIME type, magic bytes, dimensions, and file size.
    Supports multi-model ensemble fusion, temperature scaling, and dynamic threshold profiles.
    """
    safe_filename = os.path.basename(file.filename or "uploaded.png")

    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=APIErrorResponse(
                error_code="READ_FAILURE",
                message=f"Failed to read upload stream: {e!s}",
                details=[ErrorDetail(field="file", issue="Stream read error.")],
            ).model_dump(),
        ) from e

    # Perform strict validation
    validate_image_payload(content, safe_filename, file.content_type)

    service = get_service()
    try:
        base_resp = service.predict(
            content, filename=safe_filename, threshold=threshold, profile=profile
        )
        api_resp = ImageDetectionAPIResponse(
            filename=base_resp.filename,
            verdict=base_resp.verdict,
            is_ai=base_resp.is_ai,
            confidence=base_resp.confidence,
            probabilities=base_resp.probabilities,
            image_metadata=base_resp.image_metadata,
            latency_ms=base_resp.latency_ms,
            model_version=base_resp.model_version,
            device=base_resp.device,
            ensemble_metadata=base_resp.ensemble_metadata,
            calibration=base_resp.calibration,
            request_id=str(uuid.uuid4()),
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK, content=api_resp.model_dump()
        )
    except (EmptyImageError, UnsupportedFormatError, CorruptedImageError) as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=APIErrorResponse(
                error_code="INFERENCE_PREPROCESSING_ERROR",
                message=str(e),
                details=[ErrorDetail(field="file", issue=str(e))],
            ).model_dump(),
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=APIErrorResponse(
                error_code="INTERNAL_ERROR",
                message=f"Unexpected error during inference: {e!s}",
            ).model_dump(),
        ) from e


@router.post(
    "/base64",
    response_model=ImageDetectionAPIResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {"model": APIErrorResponse, "description": "Invalid Base64 payload"},
        413: {"model": APIErrorResponse, "description": "Payload exceeds 15 MB limit"},
        415: {"model": APIErrorResponse, "description": "Unsupported media format"},
        422: {
            "model": APIErrorResponse,
            "description": "Corrupted or invalid dimensions",
        },
    },
)
async def detect_image_base64(
    payload: ImageBase64Payload,
    threshold: Optional[float] = Query(
        None,
        ge=0.01,
        le=0.99,
        description="Optional custom decision threshold tau in [0.01, 0.99]",
    ),
    profile: Optional[str] = Query(
        None,
        description="Optional calibrated profile name (balanced, high_precision, high_recall, max_f1, youden_j)",
    ),
) -> JSONResponse:
    """
    Execute image detection inference on a Base64-encoded string or RFC 2397 Data URI.
    Supports multi-model ensemble fusion, temperature scaling, and dynamic threshold profiles.
    """
    raw_str = payload.image_data.strip()
    if not raw_str:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=APIErrorResponse(
                error_code="EMPTY_PAYLOAD",
                message="Base64 payload string cannot be empty.",
                details=[ErrorDetail(field="image_data", issue="Payload is empty.")],
            ).model_dump(),
        )

    # Strip Data URI prefix if present
    if ";base64," in raw_str:
        raw_b64 = raw_str.split(";base64,")[-1]
    else:
        raw_b64 = raw_str

    try:
        content = base64.b64decode(raw_b64, validate=True)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=APIErrorResponse(
                error_code="INVALID_BASE64",
                message=f"Invalid Base64 encoding: {e!s}",
                details=[
                    ErrorDetail(field="image_data", issue="Failed base64 decoding.")
                ],
            ).model_dump(),
        ) from e

    safe_filename = os.path.basename(payload.filename or "upload.png")
    validate_image_payload(content, safe_filename)

    service = get_service()
    try:
        base_resp = service.predict(
            content, filename=safe_filename, threshold=threshold, profile=profile
        )
        api_resp = ImageDetectionAPIResponse(
            filename=base_resp.filename,
            verdict=base_resp.verdict,
            is_ai=base_resp.is_ai,
            confidence=base_resp.confidence,
            probabilities=base_resp.probabilities,
            image_metadata=base_resp.image_metadata,
            latency_ms=base_resp.latency_ms,
            model_version=base_resp.model_version,
            device=base_resp.device,
            ensemble_metadata=base_resp.ensemble_metadata,
            calibration=base_resp.calibration,
            request_id=str(uuid.uuid4()),
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK, content=api_resp.model_dump()
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=APIErrorResponse(
                error_code="INFERENCE_ERROR",
                message=f"Failed to process base64 image: {e!s}",
            ).model_dump(),
        ) from e


# --------------------------------------------------------------------------
# Batch Detection Endpoints
# --------------------------------------------------------------------------
@router.post(
    "/batch",
    response_model=BatchImageDetectionAPIResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {
            "model": APIErrorResponse,
            "description": "Empty batch or exceeds maximum batch limit",
        },
    },
)
async def detect_image_batch(
    files: List[UploadFile] = File(
        ...,
        description="Multiple multipart image uploads (1 to 32 files) for batched inference",
    ),
    threshold: Optional[float] = Query(
        None,
        ge=0.01,
        le=0.99,
        description="Optional custom decision threshold tau in [0.01, 0.99]",
    ),
    profile: Optional[str] = Query(
        None,
        description="Optional calibrated profile name (balanced, high_precision, high_recall, max_f1, youden_j)",
    ),
) -> JSONResponse:
    """
    Executes high-throughput batch inference across multiple uploaded images.
    Implements tensor collation, dynamic chunking (B <= 32), and resilient per-item failure isolation.
    Supports multi-model ensemble fusion, temperature scaling, and dynamic threshold profiles.
    """
    if not files or len(files) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=APIErrorResponse(
                error_code="EMPTY_BATCH",
                message="No image files provided in batch upload.",
                details=[ErrorDetail(field="files", issue="Batch list is empty.")],
            ).model_dump(),
        )

    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=APIErrorResponse(
                error_code="BATCH_TOO_LARGE",
                message=f"Batch size {len(files)} exceeds maximum limit of {MAX_BATCH_SIZE} images.",
                details=[
                    ErrorDetail(
                        field="files",
                        issue=f"Allowed batch range: 1 to {MAX_BATCH_SIZE} images.",
                    )
                ],
            ).model_dump(),
        )

    # Ingest payloads asynchronously
    payloads = []
    filenames = []
    for f in files:
        safe_name = os.path.basename(f.filename or "upload.png")
        filenames.append(safe_name)
        try:
            content = await f.read()
            payloads.append(content)
        except Exception:
            payloads.append(b"")

    service = get_service()
    batch_res = service.predict_batch(
        images=payloads,
        filenames=filenames,
        chunk_size=16,
        return_errors=True,
        threshold=threshold,
        profile=profile,
    )

    api_resp = BatchImageDetectionAPIResponse(
        batch_id=str(uuid.uuid4()),
        results=batch_res.results,
        errors=batch_res.errors,
        summary=batch_res.summary,
        batch_latency_ms=batch_res.batch_latency_ms,
        avg_latency_per_image_ms=batch_res.avg_latency_per_image_ms,
        chunk_size_used=batch_res.chunk_size_used,
        model_version=batch_res.model_version,
        device=batch_res.device,
    )
    return JSONResponse(status_code=status.HTTP_200_OK, content=api_resp.model_dump())


@router.post(
    "/batch/base64",
    response_model=BatchImageDetectionAPIResponse,
    status_code=status.HTTP_200_OK,
    responses={
        400: {
            "model": APIErrorResponse,
            "description": "Empty batch or exceeds maximum batch limit",
        },
    },
)
async def detect_image_batch_base64(
    payload: BatchBase64Payload,
    threshold: Optional[float] = Query(
        None,
        ge=0.01,
        le=0.99,
        description="Optional custom decision threshold tau in [0.01, 0.99]",
    ),
    profile: Optional[str] = Query(
        None,
        description="Optional calibrated profile name (balanced, high_precision, high_recall, max_f1, youden_j)",
    ),
) -> JSONResponse:
    """
    Executes high-throughput batch inference across multiple Base64 encoded images.
    Supports multi-model ensemble fusion, temperature scaling, and dynamic threshold profiles.
    """
    if not payload.images or len(payload.images) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=APIErrorResponse(
                error_code="EMPTY_BATCH",
                message="No images provided in Base64 batch payload.",
                details=[
                    ErrorDetail(field="images", issue="Image list cannot be empty.")
                ],
            ).model_dump(),
        )

    if len(payload.images) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=APIErrorResponse(
                error_code="BATCH_TOO_LARGE",
                message=f"Batch size {len(payload.images)} exceeds maximum limit of {MAX_BATCH_SIZE} images.",
                details=[
                    ErrorDetail(
                        field="images",
                        issue=f"Allowed batch range: 1 to {MAX_BATCH_SIZE} images.",
                    )
                ],
            ).model_dump(),
        )

    payloads = []
    filenames = []
    for idx, item in enumerate(payload.images):
        raw_name = item.filename or f"image_{idx + 1:03d}.png"
        filenames.append(os.path.basename(raw_name))
        raw_str = item.image_data.strip() if item.image_data else ""
        if not raw_str:
            payloads.append(b"")
            continue
        if ";base64," in raw_str:
            raw_b64 = raw_str.split(";base64,")[-1]
        else:
            raw_b64 = raw_str
        try:
            content = base64.b64decode(raw_b64, validate=True)
            payloads.append(content)
        except Exception:
            payloads.append(b"corrupted_base64_marker")

    service = get_service()
    batch_res = service.predict_batch(
        images=payloads,
        filenames=filenames,
        chunk_size=16,
        return_errors=True,
        threshold=threshold,
        profile=profile,
    )

    api_resp = BatchImageDetectionAPIResponse(
        batch_id=str(uuid.uuid4()),
        results=batch_res.results,
        errors=batch_res.errors,
        summary=batch_res.summary,
        batch_latency_ms=batch_res.batch_latency_ms,
        avg_latency_per_image_ms=batch_res.avg_latency_per_image_ms,
        chunk_size_used=batch_res.chunk_size_used,
        model_version=batch_res.model_version,
        device=batch_res.device,
    )
    return JSONResponse(status_code=status.HTTP_200_OK, content=api_resp.model_dump())


@router.get("/health", response_model=ServiceInfo, status_code=status.HTTP_200_OK)
async def health_check() -> ServiceInfo:
    """Returns runtime telemetry, model version, and acceleration hardware status."""
    service = get_service()
    return service.get_service_info()


def create_app() -> FastAPI:
    """Application factory for Image Detection microservice."""
    from fastapi.middleware.cors import CORSMiddleware

    app_instance = FastAPI(
        title="Image Detection Service",
        description="High-performance deep learning microservice for AI-generated synthetic image detection and digital forensics.",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app_instance.include_router(router)

    @app_instance.get(
        "/internal/health", status_code=status.HTTP_200_OK, tags=["Internal"]
    )
    async def internal_health():
        service = get_service()
        info = service.get_service_info()
        return {
            "status": "healthy",
            "service": info.service_name,
            "model": info.model_name,
            "device": info.device,
            "version": info.model_version,
        }

    @app_instance.get("/", status_code=status.HTTP_200_OK, tags=["Root"])
    async def root():
        return {
            "message": "Image Detection Microservice is active.",
            "docs_url": "/docs",
            "endpoints": {
                "detect_multipart": "POST /api/detect/image",
                "detect_base64": "POST /api/detect/image/base64",
                "detect_batch_multipart": "POST /api/detect/image/batch",
                "detect_batch_base64": "POST /api/detect/image/batch/base64",
                "health": "GET /api/detect/image/health",
            },
        }

    return app_instance
