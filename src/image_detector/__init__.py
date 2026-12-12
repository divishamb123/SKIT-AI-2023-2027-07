"""
Image Detection Module — real vs. AI-generated image classification
"""

from src.image_detector.model import load_baseline_model
from src.image_detector.preprocessing import (
    CorruptedImageError,
    EmptyImageError,
    decode_image,
    preprocess_image_tensor,
)
from src.image_detector.schemas import ImageInferenceResponse, PredictionVerdict
from src.image_detector.service import ImageDetectionService

__all__ = [
    "CorruptedImageError",
    "EmptyImageError",
    "ImageDetectionService",
    "ImageInferenceResponse",
    "PredictionVerdict",
    "decode_image",
    "load_baseline_model",
    "preprocess_image_tensor",
]
