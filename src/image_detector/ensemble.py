"""
ensemble.py — Image forensic ensemble of three published detectors

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

The detectors are used with their released weights; none is trained here:

* ``cnndetection``: ResNet-50 trained on ProGAN images (Wang et al., CVPR 2020).
  Looks for GAN artefacts.
* ``grag2021_ldm``: ResNet-50 without down-sampling in its first layers, trained on
  latent-diffusion images (Gragnaniello et al. 2021; Corvi et al., ICASSP 2023).
  Looks for diffusion artefacts.
* ``community_forensics``: ViT-S/16 at 384 px trained on images from 4,803 generators
  (Park and Owens, CVPR 2025). Covers many newer generators.

Each returns one logit where a higher value means "more likely synthetic".
``scripts/download_image_weights.py`` fetches the weights and
``scripts/tune_image_ensemble.py`` writes ``config/image_ensemble.json``.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Union

from PIL import Image
import torch
import torch.nn as nn
from torchvision.models import VisionTransformer, resnet50
import torchvision.transforms as T

from src.image_detector.config import (
    CNNDETECTION_CHECKPOINT,
    COMMUNITY_FORENSICS_CHECKPOINT,
    GRAG2021_CHECKPOINT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ModelNotReadyError,
    load_ensemble_config,
)
from src.image_detector.model import get_optimal_device

GAN_MEMBER = "cnndetection"
DIFFUSION_MEMBER = "grag2021_ldm"
GENERAL_MEMBER = "community_forensics"
INPUT_SIZE = 256
GENERAL_RESIZE, GENERAL_INPUT_SIZE = 440, 384
DISAGREEMENT_CONFIDENCE_CAP = 0.35
# Images per forward pass. The diffusion member keeps full resolution in its early
# layers, so 32 images at once would need about 16 GB.
GAN_FORWARD_SIZE = 32
GENERAL_FORWARD_SIZE = 16
DIFFUSION_FORWARD_SIZE = 2

_NORMALISE = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
_GENERAL_RESIZE = T.Compose(
    [T.Resize(GENERAL_RESIZE), T.CenterCrop(GENERAL_INPUT_SIZE)]
)


@dataclass(frozen=True)
class MemberLogits:
    """Raw output of every member for one image."""

    gan: float
    diffusion: float
    general: float
    gan_ms: float = 0.0
    diffusion_ms: float = 0.0
    general_ms: float = 0.0


@dataclass(frozen=True)
class FusedScore:
    """Ensemble decision inputs for one image."""

    p_ai: float
    confidence: float
    p_gan: float
    p_diffusion: float
    p_general: float
    member_gap: float  # largest difference between two members
    members_disagree: bool


def build_cnndetection() -> nn.Module:
    """ResNet-50 with a single-logit head (CNNDetection)."""
    return resnet50(weights=None, num_classes=1)


def build_grag2021() -> nn.Module:
    """
    ResNet-50 whose first convolution and max-pool keep full resolution.

    DMimageDetection applies its linear head at every position and averages the
    results. A linear layer commutes with the mean, so torchvision's average-pool
    followed by ``fc`` gives the same value.
    """
    model = resnet50(weights=None, num_classes=1)
    model.conv1.stride = (1, 1)
    model.maxpool.stride = 1
    return model


def build_community_forensics() -> nn.Module:
    """ViT-S/16 for 384 px images with a single-logit head (Community Forensics)."""
    return VisionTransformer(
        image_size=GENERAL_INPUT_SIZE,
        patch_size=16,
        num_layers=12,
        num_heads=6,
        hidden_dim=384,
        mlp_dim=1536,
        num_classes=1,
    )


def load_member(model: nn.Module, checkpoint: Union[str, Path]) -> nn.Module:
    """Load released weights strictly. A missing file is an error, never a fallback."""
    path = Path(checkpoint)
    if not path.is_file():
        raise ModelNotReadyError(
            f"Detector weights not found: {path}. "
            "Run: python scripts/download_image_weights.py"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model.eval()


def centre_crop(image: Image.Image, size: int = INPUT_SIZE) -> Image.Image:
    """Crop the centre without resampling; smaller sides are left as they are."""
    w, h = image.size
    cw, ch = min(w, size), min(h, size)
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


def prepare_gan_input(image: Image.Image) -> torch.Tensor:
    """Enlarge small images to the 256 px training scale, then take the centre."""
    short = min(image.size)
    if short < INPUT_SIZE:
        scale = INPUT_SIZE / short
        new_size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(new_size, Image.Resampling.BILINEAR)
    return _NORMALISE(centre_crop(image))


def prepare_diffusion_input(image: Image.Image) -> torch.Tensor:
    """Original pixels only: resampling would destroy the artefacts it looks for."""
    return _NORMALISE(centre_crop(image))


def prepare_general_input(image: Image.Image) -> torch.Tensor:
    """Same steps as the released test code: short side 440 px, centre 384 px."""
    return _NORMALISE(_GENERAL_RESIZE(image))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _softplus(x: float) -> float:
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def fuse(logits: MemberLogits, config: Dict) -> FusedScore:
    """
    An image is suspicious when at least one member recognises it ("noisy-OR").

    Each member knows other generators, so a low score from one says little when another
    is sure; averaging would hide that. Three steps:

    1. Calibrate each logit: ``p_i = sigmoid(scale_i * logit_i + bias_i)``.
    2. Combine: ``q = 1 - (1 - p_1)(1 - p_2)(1 - p_3)``, computed in log space.
    3. Calibrate again: ``P(AI) = sigmoid(scale * logit(q) + bias)``. This keeps the
       order of the images and makes the score readable as a probability.

    If the members differ by more than ``disagreement_gap``, the result is marked and
    its confidence is capped, as blueprint section 3.4 asks for unclear cases.
    """
    members = config["members"]
    z = [
        members[name]["scale"] * value + members[name]["bias"]
        for name, value in (
            (GAN_MEMBER, logits.gan),
            (DIFFUSION_MEMBER, logits.diffusion),
            (GENERAL_MEMBER, logits.general),
        )
    ]
    surprise = max(sum(_softplus(v) for v in z), 1e-300)  # -log(1 - q)
    logit_q = surprise + math.log(-math.expm1(-surprise))
    p = _sigmoid(config["fusion"]["scale"] * logit_q + config["fusion"]["bias"])
    calibrated = [_sigmoid(v) for v in z]
    gap = max(calibrated) - min(calibrated)
    confidence = abs(2.0 * p - 1.0)
    disagree = gap > config["disagreement_gap"]
    if disagree:
        confidence = min(confidence, DISAGREEMENT_CONFIDENCE_CAP)
    return FusedScore(p, confidence, *calibrated, gap, disagree)


class ImageEnsembleDetector:
    """Runs every member and fuses their outputs."""

    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None,
        gan_checkpoint: Union[str, Path] = CNNDETECTION_CHECKPOINT,
        diffusion_checkpoint: Union[str, Path] = GRAG2021_CHECKPOINT,
        general_checkpoint: Union[str, Path] = COMMUNITY_FORENSICS_CHECKPOINT,
        config: Optional[Dict] = None,
    ):
        self.device = (
            device
            if isinstance(device, torch.device)
            else get_optimal_device(device or None)
        )
        self.config = config or load_ensemble_config()
        self.gan = load_member(build_cnndetection(), gan_checkpoint).to(self.device)
        self.diffusion = load_member(build_grag2021(), diffusion_checkpoint).to(
            self.device
        )
        self.general = load_member(build_community_forensics(), general_checkpoint).to(
            self.device
        )

    def _run(
        self, model: nn.Module, inputs: List[torch.Tensor], forward_size: int
    ) -> List[float]:
        """Forward equally sized inputs together; results keep the input order."""
        groups: Dict[torch.Size, List[int]] = {}
        for i, x in enumerate(inputs):
            groups.setdefault(x.shape, []).append(i)
        out = [0.0] * len(inputs)
        with torch.inference_mode():
            for group in groups.values():
                for start in range(0, len(group), forward_size):
                    indices = group[start : start + forward_size]
                    batch = torch.stack([inputs[i] for i in indices]).to(self.device)
                    for i, value in zip(indices, model(batch).flatten().tolist()):
                        out[i] = value
        return out

    def score(self, images: Sequence[Image.Image]) -> List[MemberLogits]:
        """Raw member logits for RGB images. Latency is averaged over the batch."""
        if not images:
            return []
        t0 = time.perf_counter()
        gan = self._run(
            self.gan, [prepare_gan_input(i) for i in images], GAN_FORWARD_SIZE
        )
        t1 = time.perf_counter()
        diff = self._run(
            self.diffusion,
            [prepare_diffusion_input(i) for i in images],
            DIFFUSION_FORWARD_SIZE,
        )
        t2 = time.perf_counter()
        general = self._run(
            self.general,
            [prepare_general_input(i) for i in images],
            GENERAL_FORWARD_SIZE,
        )
        t3 = time.perf_counter()
        ms = [1000.0 * t / len(images) for t in (t1 - t0, t2 - t1, t3 - t2)]
        return [MemberLogits(*z, *ms) for z in zip(gan, diff, general)]

    def fuse(self, logits: MemberLogits) -> FusedScore:
        return fuse(logits, self.config)
