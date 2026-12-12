"""
service.py — Image detection service: decode, score, fuse, apply threshold

Member: Divisha Manak Bohra (23ESKCA038)

The default model is the two-detector ensemble in ensemble.py. ``enable_ensemble=False``
selects the ResNet-18 CIFAKE baseline from Sprint 2. Missing weights raise
``ModelNotReadyError``: the service never answers with an untrained network.
"""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image
import torch
import torch.nn.functional as F

from src.image_detector.config import (
    DEFAULT_PROFILE,
    MAX_BATCH_SIZE,
    MODEL_VERSION_ENSEMBLE,
    MODEL_VERSION_RESNET,
    SUPPORTED_FORMATS,
    load_baseline_config,
)
from src.image_detector.ensemble import (
    DIFFUSION_MEMBER,
    GAN_MEMBER,
    FusedScore,
    ImageEnsembleDetector,
    MemberLogits,
)
from src.image_detector.model import get_optimal_device, load_baseline_model
from src.image_detector.preprocessing import (
    CorruptedImageError,
    EmptyImageError,
    UnsupportedFormatError,
    decode_image,
    preprocess_image_tensor,
)
from src.image_detector.schemas import (
    BatchImageInferenceResponse,
    BatchItemError,
    BatchSummary,
    CalibrationMetadata,
    ClassProbabilities,
    EnsembleMetadata,
    ImageInferenceResponse,
    ImageMetadata,
    PredictionVerdict,
    ServiceInfo,
    SubModelPrediction,
)

ImageInput = Union[bytes, str, Path, Image.Image]

ERROR_CODES = (
    (EmptyImageError, "EMPTY_PAYLOAD"),
    (UnsupportedFormatError, "UNSUPPORTED_FORMAT"),
    (CorruptedImageError, "CORRUPTED_IMAGE"),
)


class UnknownProfileError(ValueError):
    """Raised when a request names a threshold profile that does not exist."""


def _verdict(p_ai: float, tau: float) -> PredictionVerdict:
    return PredictionVerdict.AI_GENERATED if p_ai >= tau else PredictionVerdict.REAL


def _probabilities(p_ai: float) -> ClassProbabilities:
    return ClassProbabilities(real=1.0 - p_ai, ai_generated=p_ai)


class ImageDetectionService:
    """Scores single images and batches."""

    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None,
        enable_ensemble: bool = True,
        detector: Optional[ImageEnsembleDetector] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        default_profile: str = DEFAULT_PROFILE,
    ):
        if not isinstance(device, torch.device):
            device = get_optimal_device(device)
        self.default_profile = default_profile
        self.is_ensemble = enable_ensemble
        self.detector: Optional[ImageEnsembleDetector] = None
        if enable_ensemble:
            self.detector = detector or ImageEnsembleDetector(device=device)
            self.device = self.detector.device
            self.model_version = MODEL_VERSION_ENSEMBLE
            self.profiles: Dict[str, Dict[str, Any]] = self.detector.config["profiles"]
            self.temperature = None
            self.fitted_on = self.detector.config["fitted_on"]
        else:
            self.model, self.device = load_baseline_model(checkpoint_path, device)
            baseline = load_baseline_config()
            self.model_version = MODEL_VERSION_RESNET
            self.temperature = float(baseline["temperature"])
            self.profiles = {DEFAULT_PROFILE: {"threshold": baseline["threshold"]}}
            self.fitted_on = baseline["fitted_on"]

    # ------------------------------------------------------------------
    # Thresholds
    # ------------------------------------------------------------------
    def resolve_threshold(
        self, threshold: Optional[float] = None, profile: Optional[str] = None
    ) -> Tuple[float, str]:
        """Explicit threshold first, then the named profile, then the default."""
        if threshold is not None:
            return max(0.01, min(0.99, float(threshold))), "custom"
        name = (profile or self.default_profile).strip().lower()
        if name not in self.profiles:
            raise UnknownProfileError(
                f"Unknown profile '{name}'. Available: {sorted(self.profiles)}"
            )
        return float(self.profiles[name]["threshold"]), name

    def _calibration(
        self, p_ai: float, tau: float, profile: str, disagree: bool
    ) -> CalibrationMetadata:
        margin = abs(p_ai - tau)
        if disagree or margin < 0.10:
            tier = "LOW"
        elif margin < 0.25:
            tier = "MEDIUM"
        else:
            tier = "HIGH"
        return CalibrationMetadata(
            method=(
                "per-member logistic calibration"
                if self.is_ensemble
                else "temperature scaling"
            ),
            temperature=self.temperature,
            profile=profile,
            operating_threshold=round(tau, 4),
            margin_distance=round(margin, 4),
            confidence_tier=tier,
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def _ensemble_metadata(
        self, logits: MemberLogits, fused: FusedScore, tau: float
    ) -> EnsembleMetadata:
        assert self.detector is not None
        weights = self.detector.weights
        members = [
            (GAN_MEMBER, fused.p_gan, logits.gan_ms),
            (DIFFUSION_MEMBER, fused.p_diffusion, logits.diffusion_ms),
        ]
        mean = (fused.p_gan + fused.p_diffusion) / 2.0
        return EnsembleMetadata(
            ensemble_strategy="weighted_average_with_disagreement_rule",
            submodels=[
                SubModelPrediction(
                    model_name=name,
                    weight=weights[name],
                    verdict=_verdict(p, tau),
                    confidence=round(abs(2.0 * p - 1.0), 4),
                    probabilities=_probabilities(p),
                    latency_ms=round(ms, 2),
                )
                for name, p, ms in members
            ],
            consensus_score=round(1.0 - abs(fused.p_gan - fused.p_diffusion), 4),
            disagreement_variance=round((fused.p_gan - mean) ** 2, 6),
            members_disagree=fused.members_disagree,
        )

    def _score(
        self, images: List[Image.Image], tau: float
    ) -> List[Tuple[float, float, Optional[EnsembleMetadata]]]:
        """(P(AI), confidence, ensemble details) for each decoded RGB image."""
        if self.detector is not None:
            out = []
            for logits in self.detector.score(images):
                fused = self.detector.fuse(logits)
                meta = self._ensemble_metadata(logits, fused, tau)
                out.append((fused.p_ai, fused.confidence, meta))
            return out
        batch = torch.stack(
            [preprocess_image_tensor(i, unsqueeze=False) for i in images]
        )
        with torch.inference_mode():
            raw = self.model(batch.to(self.device)).float().cpu()
        probs = F.softmax(raw / self.temperature, dim=1)[:, 1].tolist()
        return [(p, abs(2.0 * p - 1.0), None) for p in probs]

    def _response(
        self,
        name: str,
        metadata: ImageMetadata,
        scored: Tuple[float, float, Optional[EnsembleMetadata]],
        tau: float,
        profile: str,
        latency_ms: float,
    ) -> ImageInferenceResponse:
        p_ai, confidence, ensemble = scored
        verdict = _verdict(p_ai, tau)
        return ImageInferenceResponse(
            filename=name,
            verdict=verdict,
            is_ai=verdict == PredictionVerdict.AI_GENERATED,
            confidence=round(confidence, 4),
            probabilities=_probabilities(p_ai),
            image_metadata=metadata,
            latency_ms=round(latency_ms, 2),
            model_version=self.model_version,
            device=str(self.device),
            ensemble_metadata=ensemble,
            calibration=self._calibration(
                p_ai, tau, profile, bool(ensemble and ensemble.members_disagree)
            ),
        )

    def predict(
        self,
        image_input: ImageInput,
        filename: str = "sample.png",
        threshold: Optional[float] = None,
        profile: Optional[str] = None,
    ) -> ImageInferenceResponse:
        """Score one image given as bytes, base64, path or PIL image."""
        start = time.perf_counter()
        tau, active = self.resolve_threshold(threshold, profile)
        image, metadata = decode_image(image_input)
        scored = self._score([image], tau)[0]
        elapsed = (time.perf_counter() - start) * 1000.0
        return self._response(filename, metadata, scored, tau, active, elapsed)

    def predict_batch(
        self,
        images: Sequence[Union[ImageInput, Tuple[str, ImageInput]]],
        filenames: Optional[List[str]] = None,
        chunk_size: int = 16,
        return_errors: bool = True,
        threshold: Optional[float] = None,
        profile: Optional[str] = None,
    ) -> BatchImageInferenceResponse:
        """
        Score many images. Results keep the input order; an unreadable image becomes
        an entry in ``errors`` with its original index.
        """
        start = time.perf_counter()
        chunk_size = min(max(1, chunk_size), MAX_BATCH_SIZE)
        tau, active = self.resolve_threshold(threshold, profile)

        valid: List[Tuple[str, ImageMetadata, Image.Image]] = []
        errors: List[BatchItemError] = []
        for i, item in enumerate(images):
            if isinstance(item, tuple) and len(item) == 2:
                name, payload = item
            else:
                has_name = filenames is not None and i < len(filenames)
                name, payload = filenames[i] if has_name else f"image_{i}.png", item
            try:
                image, metadata = decode_image(payload)
                valid.append((name, metadata, image))
            except Exception as exc:
                if not return_errors:
                    raise
                code = next(
                    (c for t, c in ERROR_CODES if isinstance(exc, t)),
                    "PROCESSING_ERROR",
                )
                errors.append(
                    BatchItemError(
                        index=i, filename=name, error_code=code, message=str(exc)
                    )
                )

        scored: List[Tuple[float, float, Optional[EnsembleMetadata]]] = []
        for i in range(0, len(valid), chunk_size):
            scored += self._score([v[2] for v in valid[i : i + chunk_size]], tau)

        elapsed = (time.perf_counter() - start) * 1000.0
        average = round(elapsed / len(valid), 2) if valid else 0.0
        results = [
            self._response(name, metadata, s, tau, active, average)
            for (name, metadata, _), s in zip(valid, scored)
        ]
        ai_count = sum(r.is_ai for r in results)
        mean_confidence = (
            sum(r.confidence for r in results) / len(results) if results else 0.0
        )
        return BatchImageInferenceResponse(
            results=results,
            errors=errors,
            summary=BatchSummary(
                total_submitted=len(images),
                successful_count=len(results),
                failed_count=len(errors),
                real_count=len(results) - ai_count,
                ai_generated_count=ai_count,
                mean_confidence=mean_confidence,
            ),
            batch_latency_ms=round(elapsed, 2),
            avg_latency_per_image_ms=average,
            chunk_size_used=chunk_size,
            model_version=self.model_version,
            device=str(self.device),
        )

    def get_service_info(self) -> ServiceInfo:
        return ServiceInfo(
            service_name="Image Detection Service",
            model_name=(
                "CNNDetection ResNet-50 + Grag2021 latent-diffusion ResNet-50"
                if self.is_ensemble
                else "ResNet-18 CIFAKE baseline"
            ),
            model_version=self.model_version,
            device=str(self.device),
            supported_formats=SUPPORTED_FORMATS,
            status="healthy",
        )
