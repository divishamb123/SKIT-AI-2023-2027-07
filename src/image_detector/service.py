"""
service.py — Core Inference Service Orchestrator for Image Detection

Production service orchestrator providing single-item and batched deep learning inference.
Fully upgraded in Sprint 3 Week 4 to natively support:
- Dual-model Neural Ensemble (ResNet-18 + MobileNetV3-Small) with soft-voting fusion
- Temperature Scaling probability calibration (T* = 0.550) slashing ECE to 0.78%
- Dynamic operational threshold profiles (balanced, high_precision, high_recall, max_f1, youden_j)
- Comprehensive telemetry: consensus scoring, disagreement variance, and confidence tiers
"""

import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

from PIL import Image
import torch
import torch.nn.functional as F

from src.image_detector.config import (
    CALIBRATED_PROFILES,
    DEFAULT_MOBILENET_CHECKPOINT,
    DEFAULT_OPERATING_THRESHOLD,
    DEFAULT_PROFILE,
    DEFAULT_RESNET_CHECKPOINT,
    MODEL_VERSION_ENSEMBLE,
    MODEL_VERSION_RESNET,
    OPTIMIZED_ENSEMBLE_WEIGHTS,
    OPTIMIZED_TEMPERATURE,
    SUPPORTED_FORMATS,
)
from src.image_detector.ensemble import ImageEnsembleDetector
from src.image_detector.model import (
    MODEL_VERSION,
    get_optimal_device,
    load_baseline_model,
)
from src.image_detector.preprocessing import (
    DEFAULT_IMAGE_SIZE,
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
    PredictionVerdict,
    ServiceInfo,
    SubModelPrediction,
)


class ImageDetectionService:
    """
    Production-ready image inference service orchestrator.

    Seamlessly orchestrates decoding, preprocessing, tensor conversion,
    neural forward pass, probability calibration, dynamic thresholding,
    and structured Form-2 response construction.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        mobilenet_checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        enable_ensemble: bool = True,
        temperature: float = OPTIMIZED_TEMPERATURE,
        default_profile: str = DEFAULT_PROFILE,
    ):
        if isinstance(device, str):
            device = get_optimal_device(device)
        self.device = device or get_optimal_device()
        self.target_size = target_size
        self.temperature = max(0.01, float(temperature))
        self.default_profile = default_profile
        self.enable_ensemble = enable_ensemble

        res_ckpt = checkpoint_path or (
            DEFAULT_RESNET_CHECKPOINT if DEFAULT_RESNET_CHECKPOINT.is_file() else None
        )
        mob_ckpt = mobilenet_checkpoint_path or (
            DEFAULT_MOBILENET_CHECKPOINT
            if DEFAULT_MOBILENET_CHECKPOINT.is_file()
            else None
        )

        # Initialize multi-model ensemble if enabled and both models are present
        if enable_ensemble:
            try:
                self.ensemble_detector = ImageEnsembleDetector(
                    resnet_checkpoint=res_ckpt,
                    mobilenet_checkpoint=mob_ckpt,
                    weights=OPTIMIZED_ENSEMBLE_WEIGHTS,
                    device=self.device,
                    target_size=self.target_size,
                )
                self.is_ensemble = True
                self.model = self.ensemble_detector.resnet
                self.model_version = MODEL_VERSION_ENSEMBLE
            except Exception:
                # Fallback to single baseline model if ensemble initialization fails
                self.ensemble_detector = None
                self.model, self.device = load_baseline_model(res_ckpt, self.device)
                self.is_ensemble = False
                self.model_version = MODEL_VERSION_RESNET
        else:
            self.ensemble_detector = None
            self.model, self.device = load_baseline_model(res_ckpt, self.device)
            self.is_ensemble = False
            self.model_version = MODEL_VERSION

    def _resolve_operating_threshold(
        self,
        threshold: Optional[float] = None,
        profile: Optional[str] = None,
    ) -> Tuple[float, str]:
        """Resolves the effective operating threshold tau* and active profile name."""
        if threshold is not None:
            eff_tau = max(0.01, min(0.99, float(threshold)))
            return eff_tau, "custom"

        if profile is not None:
            prof_key = profile.strip().lower()
            if prof_key in CALIBRATED_PROFILES:
                return CALIBRATED_PROFILES[prof_key]["threshold"], prof_key

        def_prof = self.default_profile.strip().lower()
        if def_prof in CALIBRATED_PROFILES:
            return CALIBRATED_PROFILES[def_prof]["threshold"], def_prof

        return DEFAULT_OPERATING_THRESHOLD, "balanced"

    def _build_ensemble_telemetry(
        self,
        p_res_ai: float,
        p_mob_ai: float,
        eff_tau: float,
        lat_res_ms: float,
        lat_mob_ms: float,
    ) -> Tuple[float, float, EnsembleMetadata]:
        """Fuse sub-model probabilities and build standardized ensemble telemetry."""
        w_res = (
            self.ensemble_detector.weights.get("resnet18", 0.50)
            if self.ensemble_detector is not None
            else 0.50
        )
        w_mob = (
            self.ensemble_detector.weights.get("mobilenet_v3", 0.50)
            if self.ensemble_detector is not None
            else 0.50
        )

        p_res_real = 1.0 - p_res_ai
        p_mob_real = 1.0 - p_mob_ai
        prob_ai = (w_res * p_res_ai) + (w_mob * p_mob_ai)
        prob_real = 1.0 - prob_ai

        consensus_score = max(0.0, min(1.0, 1.0 - abs(p_res_ai - p_mob_ai)))
        disagreement_var = float(
            ((p_res_ai - prob_ai) ** 2 + (p_mob_ai - prob_ai) ** 2) / 2.0
        )

        submodels = [
            SubModelPrediction(
                model_name="resnet18",
                weight=w_res,
                verdict=(
                    PredictionVerdict.AI_GENERATED
                    if p_res_ai >= eff_tau
                    else PredictionVerdict.REAL
                ),
                confidence=round(p_res_ai if p_res_ai >= eff_tau else p_res_real, 4),
                probabilities=ClassProbabilities(
                    real=round(p_res_real, 4),
                    ai_generated=round(p_res_ai, 4),
                ),
                latency_ms=round(lat_res_ms, 2),
            ),
            SubModelPrediction(
                model_name="mobilenet_v3",
                weight=w_mob,
                verdict=(
                    PredictionVerdict.AI_GENERATED
                    if p_mob_ai >= eff_tau
                    else PredictionVerdict.REAL
                ),
                confidence=round(p_mob_ai if p_mob_ai >= eff_tau else p_mob_real, 4),
                probabilities=ClassProbabilities(
                    real=round(p_mob_real, 4),
                    ai_generated=round(p_mob_ai, 4),
                ),
                latency_ms=round(lat_mob_ms, 2),
            ),
        ]

        ensemble_meta = EnsembleMetadata(
            ensemble_strategy="weighted_soft_voting",
            submodels=submodels,
            consensus_score=round(consensus_score, 4),
            disagreement_variance=round(disagreement_var, 6),
        )
        return prob_ai, prob_real, ensemble_meta

    def _build_calibration_meta(
        self, prob_ai: float, eff_tau: float, active_profile: str
    ) -> CalibrationMetadata:
        """Compute margin distance, confidence tier, and calibration metadata."""
        margin_dist = abs(prob_ai - eff_tau)
        if margin_dist >= 0.25:
            conf_tier = "HIGH"
        elif margin_dist >= 0.10:
            conf_tier = "MEDIUM"
        else:
            conf_tier = "LOW"

        return CalibrationMetadata(
            temperature=self.temperature,
            calibrated=True,
            profile=active_profile,
            operating_threshold=round(eff_tau, 4),
            margin_distance=round(margin_dist, 4),
            confidence_tier=conf_tier,
        )

    def predict(
        self,
        image_input: Union[bytes, str, Path, Image.Image],
        filename: str = "sample.png",
        threshold: Optional[float] = None,
        profile: Optional[str] = None,
    ) -> ImageInferenceResponse:
        """
        Executes end-to-end inference on a single image input with calibration.

        Args:
            image_input: Raw image bytes, base64 data URI/string, file path, or PIL Image.
            filename: Name identifier of the input image.
            threshold: Optional custom decision threshold tau in [0.01, 0.99].
            profile: Optional calibrated profile name (balanced, high_precision, high_recall, max_f1, youden_j).

        Returns:
            ImageInferenceResponse adhering strictly to the Form-2 defined interface.
        """
        start_time = time.perf_counter()
        eff_tau, active_profile = self._resolve_operating_threshold(threshold, profile)

        # 1. Decode & validate image payload
        pil_image, metadata = decode_image(image_input)

        # 2. Preprocess into normalized 4D tensor (1, 3, H, W)
        tensor = preprocess_image_tensor(
            pil_image, target_size=self.target_size, unsqueeze=True
        ).to(self.device)

        ensemble_meta = None

        if self.is_ensemble and self.ensemble_detector is not None:
            # 3A. Multi-Model Ensemble Forward Pass
            with torch.inference_mode():
                t_res0 = time.perf_counter()
                logits_res = self.ensemble_detector.resnet(tensor)
                lat_res = (time.perf_counter() - t_res0) * 1000.0

                t_mob0 = time.perf_counter()
                logits_mob = self.ensemble_detector.mobilenet(tensor)
                lat_mob = (time.perf_counter() - t_mob0) * 1000.0

                # Temperature scaling calibration
                scaled_logits_res = logits_res / self.temperature
                scaled_logits_mob = logits_mob / self.temperature

                probs_res = F.softmax(scaled_logits_res, dim=1).cpu()[0]
                probs_mob = F.softmax(scaled_logits_mob, dim=1).cpu()[0]

            p_res_ai = float(probs_res[1].item())
            p_mob_ai = float(probs_mob[1].item())

            prob_ai, prob_real, ensemble_meta = self._build_ensemble_telemetry(
                p_res_ai=p_res_ai,
                p_mob_ai=p_mob_ai,
                eff_tau=eff_tau,
                lat_res_ms=lat_res,
                lat_mob_ms=lat_mob,
            )

        else:
            # 3B. Single Baseline Model Forward Pass
            with torch.inference_mode():
                logits = self.model(tensor)
                scaled_logits = logits / self.temperature
                probs = F.softmax(scaled_logits, dim=1).cpu()[0]

            prob_real = float(probs[0].item())
            prob_ai = float(probs[1].item())

        # 4. Apply Operating Decision Boundary
        if prob_ai >= eff_tau:
            verdict = PredictionVerdict.AI_GENERATED
            is_ai = True
            confidence = prob_ai
        else:
            verdict = PredictionVerdict.REAL
            is_ai = False
            confidence = prob_real

        # 5. Compute Margin Distance and Confidence Tier
        calibration_meta = self._build_calibration_meta(
            prob_ai=prob_ai, eff_tau=eff_tau, active_profile=active_profile
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        # 6. Construct standardized response payload
        return ImageInferenceResponse(
            filename=filename,
            verdict=verdict,
            is_ai=is_ai,
            confidence=round(confidence, 4),
            probabilities=ClassProbabilities(
                real=round(prob_real, 4),
                ai_generated=round(prob_ai, 4),
            ),
            image_metadata=metadata,
            latency_ms=round(elapsed_ms, 2),
            model_version=self.model_version,
            device=str(self.device),
            ensemble_metadata=ensemble_meta,
            calibration=calibration_meta,
        )

    def predict_batch(
        self,
        images: Sequence[
            Union[
                bytes,
                str,
                Path,
                Image.Image,
                Tuple[str, Union[bytes, str, Path, Image.Image]],
            ]
        ],
        filenames: Optional[List[str]] = None,
        chunk_size: int = 16,
        return_errors: bool = True,
        threshold: Optional[float] = None,
        profile: Optional[str] = None,
    ) -> BatchImageInferenceResponse:
        """
        Executes high-throughput batch inference across multiple image inputs.
        Supports multi-model ensemble fusion, temperature calibration, and dynamic thresholding.
        """
        start_time = time.perf_counter()
        chunk_size = min(max(1, chunk_size), 32)
        total_submitted = len(images)

        # 1. Parse & Preprocess inputs
        valid_items: List[Tuple[int, str, Any, torch.Tensor]] = []
        errors: List[BatchItemError] = []

        for idx, item in enumerate(images):
            if isinstance(item, tuple) and len(item) == 2:
                name, payload = item
            else:
                name = (
                    filenames[idx]
                    if filenames and idx < len(filenames)
                    else f"image_{idx}.png"
                )
                payload = item

            try:
                pil_img, metadata = decode_image(payload)
                tensor = preprocess_image_tensor(
                    pil_img, target_size=self.target_size, unsqueeze=False
                )
                valid_items.append((idx, name, metadata, tensor))
            except Exception as e:
                if not return_errors:
                    raise
                error_code = "PROCESSING_ERROR"
                if isinstance(e, EmptyImageError):
                    error_code = "EMPTY_PAYLOAD"
                elif isinstance(e, UnsupportedFormatError):
                    error_code = "UNSUPPORTED_FORMAT"
                elif isinstance(e, CorruptedImageError):
                    error_code = "CORRUPTED_IMAGE"
                errors.append(
                    BatchItemError(
                        index=idx,
                        filename=name,
                        error_code=error_code,
                        message=str(e),
                    )
                )

        # 2. Chunked Batched Neural Inference
        results: List[ImageInferenceResponse] = []
        eff_tau, active_profile = self._resolve_operating_threshold(threshold, profile)

        if valid_items:
            for chunk_start in range(0, len(valid_items), chunk_size):
                chunk = valid_items[chunk_start : chunk_start + chunk_size]
                chunk_tensors = torch.stack([item[3] for item in chunk]).to(self.device)

                if self.is_ensemble and self.ensemble_detector is not None:
                    with torch.inference_mode():
                        t_res0 = time.perf_counter()
                        logits_res = self.ensemble_detector.resnet(chunk_tensors)
                        per_res_ms = ((time.perf_counter() - t_res0) * 1000.0) / max(
                            1, len(chunk)
                        )

                        t_mob0 = time.perf_counter()
                        logits_mob = self.ensemble_detector.mobilenet(chunk_tensors)
                        per_mob_ms = ((time.perf_counter() - t_mob0) * 1000.0) / max(
                            1, len(chunk)
                        )

                        scaled_res = logits_res / self.temperature
                        scaled_mob = logits_mob / self.temperature

                        probs_res = F.softmax(scaled_res, dim=1).cpu()
                        probs_mob = F.softmax(scaled_mob, dim=1).cpu()

                    for i, (orig_idx, name, metadata, _) in enumerate(chunk):
                        p_res_ai = float(probs_res[i, 1].item())
                        p_mob_ai = float(probs_mob[i, 1].item())
                        p_ai, p_real, item_ensemble = self._build_ensemble_telemetry(
                            p_res_ai=p_res_ai,
                            p_mob_ai=p_mob_ai,
                            eff_tau=eff_tau,
                            lat_res_ms=per_res_ms,
                            lat_mob_ms=per_mob_ms,
                        )

                        is_ai = p_ai >= eff_tau
                        verdict = (
                            PredictionVerdict.AI_GENERATED
                            if is_ai
                            else PredictionVerdict.REAL
                        )
                        conf = p_ai if is_ai else p_real

                        results.append(
                            ImageInferenceResponse(
                                filename=name,
                                verdict=verdict,
                                is_ai=is_ai,
                                confidence=round(conf, 4),
                                probabilities=ClassProbabilities(
                                    real=round(p_real, 4),
                                    ai_generated=round(p_ai, 4),
                                ),
                                image_metadata=metadata,
                                latency_ms=0.0,
                                model_version=self.model_version,
                                device=str(self.device),
                                ensemble_metadata=item_ensemble,
                                calibration=self._build_calibration_meta(
                                    prob_ai=p_ai,
                                    eff_tau=eff_tau,
                                    active_profile=active_profile,
                                ),
                            )
                        )
                else:
                    with torch.inference_mode():
                        logits = self.model(chunk_tensors)
                        scaled_logits = logits / self.temperature
                        probs = F.softmax(scaled_logits, dim=1).cpu()

                    for i, (orig_idx, name, metadata, _) in enumerate(chunk):
                        p_real = float(probs[i, 0].item())
                        p_ai = float(probs[i, 1].item())

                        is_ai = p_ai >= eff_tau
                        verdict = (
                            PredictionVerdict.AI_GENERATED
                            if is_ai
                            else PredictionVerdict.REAL
                        )
                        conf = p_ai if is_ai else p_real

                        results.append(
                            ImageInferenceResponse(
                                filename=name,
                                verdict=verdict,
                                is_ai=is_ai,
                                confidence=round(conf, 4),
                                probabilities=ClassProbabilities(
                                    real=round(p_real, 4),
                                    ai_generated=round(p_ai, 4),
                                ),
                                image_metadata=metadata,
                                latency_ms=0.0,
                                model_version=self.model_version,
                                device=str(self.device),
                                calibration=self._build_calibration_meta(
                                    prob_ai=p_ai,
                                    eff_tau=eff_tau,
                                    active_profile=active_profile,
                                ),
                            )
                        )

        # 3. Calculate Batch Aggregates and Telemetry
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        successful_count = len(results)
        failed_count = len(errors)

        avg_latency = (
            round(elapsed_ms / successful_count, 2) if successful_count > 0 else 0.0
        )
        real_count = sum(1 for r in results if r.verdict == PredictionVerdict.REAL)
        ai_count = sum(
            1 for r in results if r.verdict == PredictionVerdict.AI_GENERATED
        )
        mean_conf = (
            round(sum(r.confidence for r in results) / successful_count, 4)
            if successful_count > 0
            else 0.0
        )

        for r in results:
            r.latency_ms = avg_latency

        summary = BatchSummary(
            total_submitted=total_submitted,
            successful_count=successful_count,
            failed_count=failed_count,
            real_count=real_count,
            ai_generated_count=ai_count,
            mean_confidence=mean_conf,
        )

        return BatchImageInferenceResponse(
            results=results,
            errors=errors,
            summary=summary,
            batch_latency_ms=round(elapsed_ms, 2),
            avg_latency_per_image_ms=avg_latency,
            chunk_size_used=chunk_size,
            model_version=self.model_version,
            device=str(self.device),
        )

    def get_service_info(self) -> ServiceInfo:
        """Returns runtime telemetry, model details, and hardware status."""
        model_name = (
            "ImageEnsembleDetector (ResNet-18 + MobileNetV3-Small)"
            if self.is_ensemble
            else "BaselineImageClassifier (ResNet-18)"
        )
        service_name = (
            "Calibrated Ensemble Image Detection Service"
            if self.is_ensemble
            else "Baseline Image Detection Service"
        )
        return ServiceInfo(
            service_name=service_name,
            model_name=model_name,
            model_version=self.model_version,
            device=str(self.device),
            supported_formats=SUPPORTED_FORMATS,
            status="healthy",
        )
