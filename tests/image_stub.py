"""
image_stub.py — Stand-in image detector for tests that must run without the weights

The fusion, calibration, thresholds and API are the real code. Only the neural
networks are replaced: every member returns a logit that grows with how red the image is.
"""

import io
from typing import List, Sequence

from PIL import Image, ImageStat
import torch

from src.image_detector.ensemble import ImageEnsembleDetector, MemberLogits
from src.image_detector.service import ImageDetectionService

STUB_CONFIG = {
    "fitted_on": "test fixture",
    "members": {
        "cnndetection": {"scale": 1.0, "bias": 0.0},
        "grag2021_ldm": {"scale": 1.0, "bias": 0.0},
        "community_forensics": {"scale": 1.0, "bias": 0.0},
    },
    "fusion": {"scale": 1.0, "bias": 0.0},
    "disagreement_gap": 0.4,
    "profiles": {
        key: {
            "threshold": tau,
            "name": key,
            "target": "test",
            "description": "test",
            "tuning_fpr": 0.1,
            "tuning_fnr": 0.2,
        }
        for key, tau in {
            "balanced": 0.5,
            "high_precision": 0.9,
            "high_recall": 0.1,
            "max_f1": 0.45,
            "youden_j": 0.55,
        }.items()
    },
}


class StubDetector(ImageEnsembleDetector):
    """Real fusion, fake networks."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.config = STUB_CONFIG

    def score(self, images: Sequence[Image.Image]) -> List[MemberLogits]:
        out = []
        for image in images:
            red, _, blue = ImageStat.Stat(image.convert("RGB")).mean
            logit = (red - blue) / 50.0
            out.append(MemberLogits(logit, logit, logit, 1.0, 2.0, 3.0))
        return out


def make_stub_service() -> ImageDetectionService:
    return ImageDetectionService(detector=StubDetector())


def image_bytes(color=(200, 50, 50), size=(64, 64), fmt="PNG") -> bytes:
    """In-memory image: red scores as AI and blue scores as real with the stub."""
    buffer = io.BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format=fmt)
    return buffer.getvalue()
