"""
api.py — FastAPI Router for Image Detection Service

Production REST API endpoints for single and batched image forensic analysis.
"""

import base64
import io
import os
from typing import Annotated, List, Optional, Tuple

from fastapi import APIRouter, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse
from PIL import Image

from src.image_detector.config import (
    DEFAULT_PROFILE,
    MAX_BATCH_SIZE,
    MAX_DIMENSION,
    MAX_FILE_SIZE_BYTES,
    MIN_DIMENSION,
    ModelNotReadyError,
)
from src.image_detector.preprocessing import ImageProcessingError
from src.image_detector.schemas import (
    APIErrorResponse,
    BatchBase64Payload,
    BatchImageDetectionAPIResponse,
    BatchItemError,
    ErrorDetail,
    ImageBase64Payload,
    ImageDetectionAPIResponse,
    ServiceInfo,
    ThresholdProfileInfo,
    ThresholdProfilesResponse,
)
from src.image_detector.service import ImageDetectionService, UnknownProfileError

router = APIRouter(prefix="/api/detect/image", tags=["Image Detection"])

# --------------------------------------------------------------------------
# Validation Constants
# --------------------------------------------------------------------------
ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/webp"}
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

# Query parameters shared by the four detection endpoints
ThresholdQuery = Annotated[
    Optional[float],
    Query(
        ge=0.01,
        le=0.99,
        description="Optional custom decision threshold tau in [0.01, 0.99]",
    ),
]
ProfileQuery = Annotated[
    Optional[str],
    Query(
        description="Optional calibrated profile name (balanced, high_precision, high_recall, max_f1, youden_j)",
    ),
]

# Singleton service instance
_service: ImageDetectionService | None = None


def _error(
    status_code: int, code: str, message: str, field: str, issue: str
) -> HTTPException:
    """Build an HTTP error in the format every endpoint returns."""
    return HTTPException(
        status_code=status_code,
        detail=APIErrorResponse(
            error_code=code,
            message=message,
            details=[ErrorDetail(field=field, issue=issue)],
        ).model_dump(),
    )


def _decode_base64(text: str) -> bytes:
    """Decode Base64 text, with or without a data URI prefix."""
    return base64.b64decode(text.split(";base64,")[-1], validate=True)


def _check_batch_size(count: int, field: str, empty_message: str, empty_issue: str):
    """Reject empty batches and batches above the limit."""
    if count == 0:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "EMPTY_BATCH",
            empty_message,
            field,
            empty_issue,
        )
    if count > MAX_BATCH_SIZE:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "BATCH_TOO_LARGE",
            f"Batch size {count} exceeds maximum limit of {MAX_BATCH_SIZE} images.",
            field,
            f"Allowed batch range: 1 to {MAX_BATCH_SIZE} images.",
        )


def get_service() -> ImageDetectionService:
    """Load the models once. Answers 503 while weights or config are missing."""
    global _service
    if _service is None:
        try:
            _service = ImageDetectionService()
        except ModelNotReadyError as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=APIErrorResponse(
                    error_code="MODEL_NOT_READY", message=str(e)
                ).model_dump(),
            ) from e
    return _service


def _single_result(
    content: bytes, filename: str, threshold: Optional[float], profile: Optional[str]
) -> JSONResponse:
    """Run one validated image through the service and map errors to HTTP codes."""
    service = get_service()
    try:
        result = service.predict(
            content, filename=filename, threshold=threshold, profile=profile
        )
    except UnknownProfileError as e:
        raise _unknown_profile(e) from e
    except ImageProcessingError as e:
        raise _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "INFERENCE_PREPROCESSING_ERROR",
            str(e),
            "file",
            str(e),
        ) from e
    response = ImageDetectionAPIResponse(**result.model_dump())
    return JSONResponse(status_code=status.HTTP_200_OK, content=response.model_dump())


def _unknown_profile(error: UnknownProfileError) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=APIErrorResponse(
            error_code="UNKNOWN_PROFILE", message=str(error)
        ).model_dump(),
    )


def _batch_result(
    payloads: List[bytes],
    filenames: List[str],
    threshold: Optional[float],
    profile: Optional[str],
) -> JSONResponse:
    """
    Apply the single-image checks to every item, score the valid ones, and report the
    rest as per-item errors with their original position.
    """
    rejected: List[BatchItemError] = []
    accepted: List[int] = []
    for i, (content, name) in enumerate(zip(payloads, filenames)):
        try:
            validate_image_payload(content, name)
            accepted.append(i)
        except HTTPException as e:
            rejected.append(
                BatchItemError(
                    index=i,
                    filename=name,
                    error_code=e.detail["error_code"],
                    message=e.detail["message"],
                )
            )
    service = get_service()
    try:
        result = service.predict_batch(
            images=[(filenames[i], payloads[i]) for i in accepted],
            threshold=threshold,
            profile=profile,
        )
    except UnknownProfileError as e:
        raise _unknown_profile(e) from e
    for error in result.errors:
        error.index = accepted[error.index]
    result.errors = sorted(result.errors + rejected, key=lambda e: e.index)
    result.summary.total_submitted = len(payloads)
    result.summary.failed_count = len(result.errors)
    response = BatchImageDetectionAPIResponse(**result.model_dump())
    return JSONResponse(status_code=status.HTTP_200_OK, content=response.model_dump())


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
) -> Tuple[int, int]:
    """
    Executes strict multi-tier validation on uploaded image payload:
    1. Size boundary checks (0 bytes to 15 MB).
    2. Extension check.
    3. Deep magic bytes verification.
    4. Dimension sanity checks (64x64 to 8192x8192).
    """
    # Tier 1: Empty payload check
    if not file_bytes or len(file_bytes) == 0:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "EMPTY_PAYLOAD",
            "Uploaded image payload is empty (0 bytes).",
            "file",
            "File contains 0 bytes.",
        )

    # Tier 2: File size boundary check
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise _error(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "PAYLOAD_TOO_LARGE",
            f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
            "file",
            f"Received {len(file_bytes)} bytes; max is {MAX_FILE_SIZE_BYTES} bytes.",
        )

    # Tier 3: Filename extension check
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise _error(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "UNSUPPORTED_EXTENSION",
            f"File extension '{ext}' is unsupported.",
            "filename",
            f"Allowed extensions: {sorted(list(ALLOWED_EXTENSIONS))}",
        )

    # Tier 4: Magic bytes verification (guards against spoofed extension)
    detected_mime = verify_magic_bytes(file_bytes[:16])
    if detected_mime not in ALLOWED_MIME_TYPES:
        raise _error(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "INVALID_MAGIC_BYTES",
            f"Image binary header is invalid or unsupported ({detected_mime}).",
            "file",
            f"Detected MIME '{detected_mime}' not in allowed set: {sorted(list(ALLOWED_MIME_TYPES))}",
        )

    # Tier 5: Dimension bounds verification
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            w, h = img.size
            if w < MIN_DIMENSION or h < MIN_DIMENSION:
                raise _error(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "DIMENSION_TOO_SMALL",
                    f"Image resolution ({w}x{h}) is below minimum allowed ({MIN_DIMENSION}x{MIN_DIMENSION}).",
                    "dimensions",
                    f"Minimum resolution is {MIN_DIMENSION}x{MIN_DIMENSION} px.",
                )
            if w > MAX_DIMENSION or h > MAX_DIMENSION:
                raise _error(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "DIMENSION_TOO_LARGE",
                    f"Image resolution ({w}x{h}) exceeds maximum allowed ({MAX_DIMENSION}x{MAX_DIMENSION}).",
                    "dimensions",
                    f"Maximum resolution is {MAX_DIMENSION}x{MAX_DIMENSION} px.",
                )
            return w, h
    except HTTPException:
        raise
    except Exception as e:
        raise _error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "CORRUPTED_IMAGE",
            f"Failed to decode image structure: {e!s}",
            "file",
            "Image stream is corrupted or truncated.",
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
    Threshold profiles with the error rates measured on the tuning split.
    """
    service = get_service()
    response = ThresholdProfilesResponse(
        profiles={
            key: ThresholdProfileInfo(
                profile_name=key,
                name=value["name"],
                optimal_threshold=value["threshold"],
                target_objective=value["target"],
                description=value["description"],
                expected_fpr=value["tuning_fpr"],
                expected_fnr=value["tuning_fnr"],
            )
            for key, value in service.profiles.items()
        },
        default_profile=DEFAULT_PROFILE,
        fitted_on=service.fitted_on,
    )
    return JSONResponse(status_code=status.HTTP_200_OK, content=response.model_dump())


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
    threshold: ThresholdQuery = None,
    profile: ProfileQuery = None,
) -> JSONResponse:
    """
    Execute image detection inference on a multipart form-data upload.
    Checks the extension, magic bytes, dimensions, and file size.
    """
    safe_filename = os.path.basename(file.filename or "uploaded.png")

    try:
        content = await file.read()
    except Exception as e:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "READ_FAILURE",
            f"Failed to read upload stream: {e!s}",
            "file",
            "Stream read error.",
        ) from e

    validate_image_payload(content, safe_filename)
    return _single_result(content, safe_filename, threshold, profile)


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
    threshold: ThresholdQuery = None,
    profile: ProfileQuery = None,
) -> JSONResponse:
    """
    Execute image detection inference on a Base64-encoded string or RFC 2397 Data URI.
    """
    raw_str = payload.image_data.strip()
    if not raw_str:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "EMPTY_PAYLOAD",
            "Base64 payload string cannot be empty.",
            "image_data",
            "Payload is empty.",
        )

    try:
        content = _decode_base64(raw_str)
    except Exception as e:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_BASE64",
            f"Invalid Base64 encoding: {e!s}",
            "image_data",
            "Failed base64 decoding.",
        ) from e

    safe_filename = os.path.basename(payload.filename or "upload.png")
    validate_image_payload(content, safe_filename)
    return _single_result(content, safe_filename, threshold, profile)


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
    threshold: ThresholdQuery = None,
    profile: ProfileQuery = None,
) -> JSONResponse:
    """
    Scores multiple uploaded images.
    Implements tensor collation, dynamic chunking (B <= 32), and resilient per-item failure isolation.
    """
    _check_batch_size(
        len(files),
        "files",
        "No image files provided in batch upload.",
        "Batch list is empty.",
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

    return _batch_result(payloads, filenames, threshold, profile)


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
    threshold: ThresholdQuery = None,
    profile: ProfileQuery = None,
) -> JSONResponse:
    """
    Scores multiple Base64 encoded images.
    """
    _check_batch_size(
        len(payload.images),
        "images",
        "No images provided in Base64 batch payload.",
        "Image list cannot be empty.",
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
        try:
            payloads.append(_decode_base64(raw_str))
        except Exception:
            payloads.append(b"corrupted_base64_marker")

    return _batch_result(payloads, filenames, threshold, profile)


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
        description="Scores images for signs of AI generation with two published detectors.",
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
