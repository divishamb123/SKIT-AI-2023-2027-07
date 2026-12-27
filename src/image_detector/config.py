"""
config.py — Paths, limits and tuned parameters for the image detector

No tuned number is written by hand here. Weights, calibration and thresholds are read
from the JSON files that the tuning and training scripts produce.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelNotReadyError(Exception):
    """Raised when detector weights or their tuned configuration are missing."""


# Model checkpoints (not in git; see scripts/download_image_weights.py)
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CNNDETECTION_CHECKPOINT = CHECKPOINTS_DIR / "cnndetection_blur_jpg_prob0.5.pth"
GRAG2021_CHECKPOINT = CHECKPOINTS_DIR / "grag2021_latent.pth"
COMMUNITY_FORENSICS_CHECKPOINT = CHECKPOINTS_DIR / "community_forensics_384.pth"
DEFAULT_RESNET_CHECKPOINT = CHECKPOINTS_DIR / "resnet18_cifake_baseline.pth"

# Tuned parameters (in git)
CONFIG_DIR = PROJECT_ROOT / "config"
ENSEMBLE_CONFIG_PATH = CONFIG_DIR / "image_ensemble.json"
BASELINE_CONFIG_PATH = CONFIG_DIR / "image_baseline.json"

MODEL_VERSION_RESNET = "baseline-resnet18-cifake-v2.0"
MODEL_VERSION_ENSEMBLE = "ensemble-cnndetection-grag2021-commfor-v3.0"

# Image processing constants
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)  # ResNet-18 baseline only
SUPPORTED_FORMATS: List[str] = ["PNG", "JPEG", "JPG", "WEBP", "BMP"]
IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# Service limits
MAX_FILE_SIZE_BYTES: int = 15 * 1024 * 1024
MAX_BATCH_SIZE: int = 32
MIN_DIMENSION: int = 64  # the detectors are unreliable on smaller images
MAX_DIMENSION: int = 8192

DEFAULT_PROFILE: str = "balanced"


def _load_json(path: Path, producer: str) -> Dict[str, Any]:
    if not path.is_file():
        raise ModelNotReadyError(f"Missing {path}. Run: python {producer}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_ensemble_config(path: Path = ENSEMBLE_CONFIG_PATH) -> Dict[str, Any]:
    """Member and fusion calibration, disagreement gap and threshold profiles."""
    return _load_json(path, "scripts/tune_image_ensemble.py")


def load_baseline_config(path: Path = BASELINE_CONFIG_PATH) -> Dict[str, Any]:
    """Temperature and threshold of the ResNet-18 CIFAKE baseline."""
    return _load_json(path, "scripts/train_image_model.py")
