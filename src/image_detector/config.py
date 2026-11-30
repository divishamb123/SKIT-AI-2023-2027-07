"""
config.py — Centralized Configuration & Environment Settings for Image Detector

Production configuration settings, file paths, model versions, and operating constants.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Model Checkpoint Locations
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_RESNET_CHECKPOINT = CHECKPOINTS_DIR / "resnet18_cifake.pth"
DEFAULT_MOBILENET_CHECKPOINT = CHECKPOINTS_DIR / "mobilenetv3_cifake.pth"

# Model Versions
MODEL_VERSION_RESNET = "baseline-resnet18-v1.0"
MODEL_VERSION_ENSEMBLE = "ensemble-resnet18-mobilenetv3-v1.0"

# Target Image Processing Constants
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)
SUPPORTED_FORMATS: List[str] = ["PNG", "JPEG", "JPG", "WEBP", "BMP"]
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# Validation & Service Bounds
MAX_FILE_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB
MAX_BATCH_SIZE: int = 32  # Dynamic chunking ceiling
MIN_DIMENSION: int = 16
MAX_DIMENSION: int = 8192

# Mathematically Optimized Weights (Derived from Validation Grid Search)
OPTIMIZED_ENSEMBLE_WEIGHTS: Dict[str, float] = {
    "resnet18": 0.50,
    "mobilenet_v3": 0.50,
}

# Probability Temperature Scaling Calibration
OPTIMIZED_TEMPERATURE: float = 0.550

# Calibrated Decision Threshold Profiles
CALIBRATED_PROFILES: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "threshold": 0.4700,
        "name": "Balanced (Equal Error Rate)",
        "target": "Min |FPR - FNR| (1.4% parity)",
        "description": "General-purpose scanning with optimal balance between false alarms and missed fakes",
        "expected_fpr": 0.025,
        "expected_fnr": 0.039,
    },
    "high_precision": {
        "threshold": 0.8500,
        "name": "High Precision (Conservative)",
        "target": "FPR <= 1.0%, Maximize Precision",
        "description": "Conservative profile preventing false accusations of authentic photos",
        "expected_fpr": 0.010,
        "expected_fnr": 0.071,
    },
    "high_recall": {
        "threshold": 0.1500,
        "name": "High Recall (Forensic Sweep)",
        "target": "Recall >= 97.8%, Catch All Fakes",
        "description": "Forensic sweep maximizing detection of synthetic images",
        "expected_fpr": 0.047,
        "expected_fnr": 0.022,
    },
    "max_f1": {
        "threshold": 0.4700,
        "name": "Maximum F1-Score",
        "target": "Max Harmonic Mean (F1 = 0.9678)",
        "description": "Optimal harmonic balance between precision and recall",
        "expected_fpr": 0.025,
        "expected_fnr": 0.039,
    },
    "youden_j": {
        "threshold": 0.4700,
        "name": "Youden's J Informedness",
        "target": "Max Sensitivity + Specificity - 1 (J = 0.9360)",
        "description": "Optimal informedness maximizing true detection while penalizing errors",
        "expected_fpr": 0.025,
        "expected_fnr": 0.039,
    },
}

DEFAULT_PROFILE: str = "balanced"
DEFAULT_OPERATING_THRESHOLD: float = 0.4700

# Legacy compatibility thresholds
TUNED_THRESHOLDS: Dict[str, float] = {
    "balanced_eer": 0.4700,
    "high_precision": 0.8500,
    "high_recall": 0.1500,
    "max_f1": 0.4700,
    "default": 0.5000,
}


class ModelNotReadyError(Exception):
    """Raised when inference is requested but required model checkpoints are missing."""

    pass
