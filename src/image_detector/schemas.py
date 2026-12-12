"""
schemas.py — Strictly Defined Input/Output Interface for Image Detection Service

Production Pydantic schema contracts for single and batched image forensic inference.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid

from pydantic import BaseModel, Field, field_validator


class PredictionVerdict(str, Enum):
    REAL = "REAL"
    AI_GENERATED = "AI_GENERATED"


def round4(value: float) -> float:
    """Validator shared by the score fields."""
    return round(float(value), 4)


class ClassProbabilities(BaseModel):
    """Class probabilities for binary classification."""

    real: float = Field(
        ..., ge=0.0, le=1.0, description="Probability that the image is authentic/real"
    )
    ai_generated: float = Field(
        ..., ge=0.0, le=1.0, description="Probability that the image is AI-generated"
    )

    _rounded = field_validator("real", "ai_generated")(round4)


class ImageMetadata(BaseModel):
    """Extracted visual properties of the processed image."""

    width: int = Field(..., gt=0, description="Original image width in pixels")
    height: int = Field(..., gt=0, description="Original image height in pixels")
    channels: int = Field(..., ge=1, le=4, description="Number of color channels")
    format: str = Field(
        ..., description="Detected image encoding format (PNG, JPEG, WEBP, etc.)"
    )


class ImageBase64Payload(BaseModel):
    """JSON payload for Base64 image detection request."""

    image_data: str = Field(
        ...,
        description="Base64-encoded image string or RFC 2397 Data URI (e.g. data:image/png;base64,...)",
    )
    filename: str = Field(
        default="upload.png",
        description="Optional client-provided filename identifier",
    )


class ImageInferenceResponse(BaseModel):
    """Standardized output response contract conforming to Form-2 specification."""

    filename: str = Field(..., description="Target image filename")
    verdict: PredictionVerdict = Field(
        ..., description="Categorical classification verdict (REAL / AI_GENERATED)"
    )
    is_ai: bool = Field(
        ...,
        description="Convenience boolean flag indicating whether the image is synthetic",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Certainty 0-1: |2p - 1|, reduced when the ensemble members disagree. Not a probability.",
    )
    probabilities: ClassProbabilities = Field(
        ..., description="Decomposed class probability distributions"
    )
    image_metadata: ImageMetadata = Field(
        ..., description="Extracted resolution and encoding metadata"
    )
    latency_ms: float = Field(
        ..., ge=0.0, description="Inference execution duration in milliseconds"
    )
    model_version: str = Field(
        ..., description="Identifier and version of the detection model"
    )
    device: str = Field(
        ..., description="Computing hardware used for inference (cpu, cuda, mps)"
    )
    ensemble_metadata: Optional["EnsembleMetadata"] = Field(
        default=None,
        description="Detailed submodel breakdown if generated via multi-model ensemble",
    )
    calibration: Optional["CalibrationMetadata"] = Field(
        default=None,
        description="Calibration and threshold telemetry for probability outputs",
    )


class SubModelPrediction(BaseModel):
    """Prediction output from an individual constituent model in the ensemble."""

    model_name: str = Field(
        ...,
        description="Identifier of the constituent model (cnndetection, grag2021_ldm)",
    )
    weight: float = Field(
        ..., ge=0.0, le=1.0, description="Normalized weight assigned to this submodel"
    )
    verdict: PredictionVerdict = Field(..., description="Constituent model verdict")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Constituent model confidence score"
    )
    probabilities: ClassProbabilities = Field(
        ..., description="Decomposed class probability distributions from this submodel"
    )
    latency_ms: Optional[float] = Field(
        default=None, description="Submodel execution duration in milliseconds"
    )


class EnsembleMetadata(BaseModel):
    """Forensic consensus telemetry for multi-model ensemble."""

    ensemble_strategy: str = Field(
        ...,
        description="Ensemble fusion strategy",
    )
    submodels: List[SubModelPrediction] = Field(
        ..., description="Breakdown of predictions from all constituent ensemble models"
    )
    consensus_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Consensus agreement metric between submodels (1.0 = unanimous agreement)",
    )
    disagreement_variance: float = Field(
        ...,
        ge=0.0,
        description="Statistical variance of predicted AI probabilities across constituent models",
    )
    members_disagree: bool = Field(
        default=False,
        description="True when the members differ by more than the tuned gap; the score is then pulled towards 0.5 and confidence is capped at 0.35",
    )


class CalibrationMetadata(BaseModel):
    """Forensic probability calibration and decision boundary telemetry."""

    method: str = Field(..., description="How raw model outputs were calibrated")
    temperature: Optional[float] = Field(
        default=None, description="Temperature, when temperature scaling is used"
    )
    profile: str = Field(
        ...,
        description="Operating profile name used for decision boundary",
    )
    operating_threshold: float = Field(
        ..., description="Operating threshold tau used for classification"
    )
    margin_distance: float = Field(
        ...,
        description="Absolute distance between predicted AI probability and operating threshold |P(AI) - tau|",
    )
    confidence_tier: str = Field(
        ...,
        description="HIGH (margin >= 0.25), MEDIUM (>= 0.10) or LOW (borderline, or members disagree)",
    )


class ThresholdProfileInfo(BaseModel):
    """Metadata describing an operational threshold profile."""

    profile_name: str = Field(..., description="Machine-readable profile identifier")
    name: str = Field(..., description="Human-readable profile title")
    optimal_threshold: float = Field(
        ..., description="Optimal decision boundary threshold tau*"
    )
    target_objective: str = Field(..., description="Primary metric optimization goal")
    description: str = Field(..., description="Operating use-case description")
    expected_fpr: float = Field(
        ..., description="False positive rate on the tuning split"
    )
    expected_fnr: float = Field(
        ..., description="False negative rate on the tuning split"
    )


class ThresholdProfilesResponse(BaseModel):
    """API response schema for GET /api/detect/image/profiles."""

    profiles: Dict[str, ThresholdProfileInfo] = Field(
        ..., description="Dictionary of available operational threshold profiles"
    )
    default_profile: str = Field(
        default="balanced",
        description="Default operational profile for general-purpose inference",
    )
    fitted_on: str = Field(..., description="Data the thresholds were chosen on")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of metadata retrieval",
    )


class ImageDetectionAPIResponse(ImageInferenceResponse):
    """Enhanced public API response payload with tracking metadata."""

    request_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique UUID tracking ID for this inference request",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of prediction execution",
    )
    status: str = Field(default="success", description="API response execution status")


class ErrorDetail(BaseModel):
    """Specific error descriptor."""

    field: Optional[str] = Field(
        None, description="Associated request parameter or field"
    )
    issue: str = Field(..., description="Explanation of validation failure or error")


class APIErrorResponse(BaseModel):
    """RFC 7807 compliant standardized API error response."""

    error_code: str = Field(
        ..., description="Machine-readable error classification code"
    )
    message: str = Field(..., description="Human-readable error explanation")
    details: Optional[List[ErrorDetail]] = Field(
        None, description="Granular error breakdowns"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of error event",
    )
    extra: Optional[Dict[str, Any]] = Field(
        None, description="Contextual debugging info"
    )


class ServiceInfo(BaseModel):
    """Operational status and metadata of the inference service."""

    service_name: str = "Image Detection Inference Service"
    model_name: str
    model_version: str
    device: str
    supported_formats: List[str]
    status: str = "healthy"


# --------------------------------------------------------------------------
# Batch Processing Schemas
# --------------------------------------------------------------------------


class BatchItemError(BaseModel):
    """Failure descriptor for an individual image item within a batch."""

    index: int = Field(
        ..., description="0-indexed position of the item in the submitted batch"
    )
    filename: str = Field(..., description="Filename identifier of the failed image")
    error_code: str = Field(
        ..., description="Machine-readable error classification code"
    )
    message: str = Field(..., description="Explanation of processing failure")


class BatchSummary(BaseModel):
    """Aggregated analytical summary of batch inference results."""

    total_submitted: int = Field(
        ..., ge=0, description="Total number of images submitted in the batch"
    )
    successful_count: int = Field(
        ..., ge=0, description="Number of images successfully processed"
    )
    failed_count: int = Field(
        ..., ge=0, description="Number of images that failed processing"
    )
    real_count: int = Field(
        ..., ge=0, description="Number of images classified as authentic REAL"
    )
    ai_generated_count: int = Field(
        ..., ge=0, description="Number of images classified as synthetic AI_GENERATED"
    )
    mean_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Mean confidence across successful predictions"
    )

    _rounded = field_validator("mean_confidence")(round4)


class BatchImageInferenceResponse(BaseModel):
    """Standardized batch inference output contract."""

    results: List[ImageInferenceResponse] = Field(
        default_factory=list,
        description="Individual inference predictions for successfully processed images",
    )
    errors: List[BatchItemError] = Field(
        default_factory=list,
        description="Details of any failed images in the batch",
    )
    summary: BatchSummary = Field(
        ..., description="Aggregated summary statistics for the processed batch"
    )
    batch_latency_ms: float = Field(
        ..., ge=0.0, description="Total batch execution time in milliseconds"
    )
    avg_latency_per_image_ms: float = Field(
        ...,
        ge=0.0,
        description="Average execution latency per successfully processed image",
    )
    chunk_size_used: int = Field(
        ..., gt=0, description="Tensor collation chunk size applied during inference"
    )
    model_version: str = Field(
        ..., description="Identifier and version of the detection model"
    )
    device: str = Field(
        ..., description="Computing hardware used for inference (cpu, cuda, mps)"
    )


class BatchImageDetectionAPIResponse(BatchImageInferenceResponse):
    """Public API batch response contract with tracking metadata."""

    batch_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique UUID tracking ID for this batch request",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of batch execution",
    )
    status: str = Field(
        default="success", description="API batch response execution status"
    )


class BatchBase64Item(BaseModel):
    """Single item entry for Base64 batch submission."""

    image_data: str = Field(
        ..., description="Base64-encoded image string or RFC 2397 Data URI"
    )
    filename: Optional[str] = Field(
        default=None, description="Optional filename identifier"
    )


class BatchBase64Payload(BaseModel):
    """Request payload for multi-image Base64 batch inference."""

    images: List[BatchBase64Item] = Field(
        ...,
        description="List of base64-encoded images to process in batch (1 to 32 items)",
    )


# --------------------------------------------------------------------------
# Grouped Evaluation Schemas (Sprint 2 Week 4)
# --------------------------------------------------------------------------


class ConfusionMatrixMetrics(BaseModel):
    """Confusion matrix metrics for binary classification."""

    tp: int = Field(..., ge=0, description="True Positives (AI correctly identified)")
    fp: int = Field(..., ge=0, description="False Positives (Real misclassified as AI)")
    tn: int = Field(..., ge=0, description="True Negatives (Real correctly identified)")
    fn: int = Field(..., ge=0, description="False Negatives (AI misclassified as Real)")


class GroupEvaluationMetrics(BaseModel):
    """Granular evaluation metrics computed across a defined sample group."""

    group_name: str = Field(..., description="Identifier name of the evaluated group")
    group_type: str = Field(
        ...,
        description="Grouping dimension (e.g. generator, class, split, batch_size, format)",
    )
    sample_count: int = Field(..., ge=0, description="Total samples in this group")
    successful_count: int = Field(
        ..., ge=0, description="Samples successfully evaluated"
    )
    failed_count: int = Field(..., ge=0, description="Samples that failed evaluation")
    accuracy: float = Field(
        ..., ge=0.0, le=1.0, description="Accuracy score (TP+TN)/(TP+TN+FP+FN)"
    )
    precision: float = Field(
        ..., ge=0.0, le=1.0, description="Precision score TP/(TP+FP)"
    )
    recall: float = Field(
        ..., ge=0.0, le=1.0, description="Recall / True Positive Rate TP/(TP+FN)"
    )
    specificity: float = Field(
        ..., ge=0.0, le=1.0, description="Specificity / True Negative Rate TN/(TN+FP)"
    )
    f1_score: float = Field(
        ..., ge=0.0, le=1.0, description="Harmonic mean of precision and recall"
    )
    mean_confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Average confidence score across group"
    )
    confusion_matrix: ConfusionMatrixMetrics = Field(
        ..., description="Raw count confusion matrix"
    )
    total_latency_ms: float = Field(
        ..., ge=0.0, description="Total group inference execution time in milliseconds"
    )
    avg_latency_ms: float = Field(
        ..., ge=0.0, description="Average latency per item in milliseconds"
    )
    throughput_fps: float = Field(
        ..., ge=0.0, description="Throughput in frames (images) per second"
    )


class GroupedEvaluationReport(BaseModel):
    """Consolidated grouped evaluation report across datasets and partitions."""

    report_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique UUID tracking ID for this evaluation report",
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of evaluation run",
    )
    model_version: str = Field(..., description="Detection model version evaluated")
    device: str = Field(..., description="Compute hardware utilized (cpu, mps, cuda)")
    overall_metrics: GroupEvaluationMetrics = Field(
        ..., description="Overall metrics across all evaluated samples"
    )
    group_breakdowns: Dict[str, List[GroupEvaluationMetrics]] = Field(
        default_factory=dict,
        description="Categorized evaluation breakdowns by grouping key",
    )
    notes: Optional[str] = Field(
        None, description="Qualitative evaluation observations and notes"
    )


# Resolve Pydantic forward references
ImageInferenceResponse.model_rebuild()
ImageDetectionAPIResponse.model_rebuild()
