"""
test_image_ensemble.py — Fusion rule, member inputs and missing-weights behaviour

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)
"""

import math

from PIL import Image
import pytest
import torch

from src.image_detector.config import (
    CNNDETECTION_CHECKPOINT,
    GRAG2021_CHECKPOINT,
    ModelNotReadyError,
)
from src.image_detector.ensemble import (
    ImageEnsembleDetector,
    MemberLogits,
    build_cnndetection,
    fuse,
    load_member,
    prepare_diffusion_input,
    prepare_gan_input,
)
from tests.image_stub import STUB_CONFIG, StubDetector

needs_weights = pytest.mark.skipif(
    not (CNNDETECTION_CHECKPOINT.is_file() and GRAG2021_CHECKPOINT.is_file()),
    reason="needs the detector weights (python scripts/download_image_weights.py)",
)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def fused(p_gan: float, p_diff: float, w_gan: float = 0.5):
    members = {
        "cnndetection": {"scale": 1.0, "bias": 0.0, "weight": w_gan},
        "grag2021_ldm": {"scale": 1.0, "bias": 0.0, "weight": 1.0 - w_gan},
    }
    config = {**STUB_CONFIG, "members": members}
    return fuse(MemberLogits(logit(p_gan), logit(p_diff)), config)


def test_blueprint_disagreement_example():
    """Blueprint: p_gan=0.95 and p_diff=0.10 must give an uncertain result."""
    result = fused(0.95, 0.10)
    assert result.members_disagree
    assert 0.4 < result.p_ai < 0.6
    assert result.confidence <= 0.35


def test_agreement_is_a_plain_weighted_average():
    result = fused(0.9, 0.8, w_gan=0.6)
    assert not result.members_disagree
    assert result.p_ai == pytest.approx(0.6 * 0.9 + 0.4 * 0.8)
    assert result.confidence == pytest.approx(abs(2 * 0.86 - 1) * (1 - 0.1))


def test_calibration_uses_scale_and_bias():
    members = {
        "cnndetection": {"scale": 0.5, "bias": 5.0, "weight": 0.5},
        "grag2021_ldm": {"scale": 1.0, "bias": 0.0, "weight": 0.5},
    }
    result = fuse(MemberLogits(-10.0, 0.0), {**STUB_CONFIG, "members": members})
    assert result.p_gan == pytest.approx(0.5)
    assert result.p_diffusion == pytest.approx(0.5)


def test_member_inputs():
    """The GAN member enlarges small images; the diffusion member never resamples."""
    small, large = Image.new("RGB", (128, 200)), Image.new("RGB", (500, 300))
    assert prepare_gan_input(small).shape == (3, 256, 256)
    assert prepare_diffusion_input(small).shape == (3, 200, 128)
    assert prepare_gan_input(large).shape == (3, 256, 256)
    assert prepare_diffusion_input(large).shape == (3, 256, 256)


def test_mixed_sizes_keep_input_order():
    """Images are grouped by size and split into small passes, then put back in order."""
    detector = StubDetector()

    def mean_of_first_channel(batch):
        return batch[:, 0].mean(dim=(1, 2)).unsqueeze(1)

    inputs = [torch.full((3, 8 + i % 2, 8), float(i)) for i in range(7)]
    assert detector._run(mean_of_first_channel, inputs, 2) == list(range(7))


def test_missing_weights_are_an_error(tmp_path):
    with pytest.raises(ModelNotReadyError, match="download_image_weights"):
        load_member(build_cnndetection(), tmp_path / "absent.pth")


@needs_weights
def test_released_weights_single_and_batch_agree():
    """Real networks: a batch gives the same logits as one image at a time."""
    torch.manual_seed(0)
    images = [
        Image.fromarray(torch.randint(0, 256, (n, n, 3), dtype=torch.uint8).numpy())
        for n in (96, 160, 96)
    ]
    detector = ImageEnsembleDetector(device="cpu", config=STUB_CONFIG)
    batch = detector.score(images)
    for image, expected in zip(images, batch):
        alone = detector.score([image])[0]
        assert alone.gan == pytest.approx(expected.gan, abs=1e-3)
        assert alone.diffusion == pytest.approx(expected.diffusion, abs=1e-3)
