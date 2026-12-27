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
    COMMUNITY_FORENSICS_CHECKPOINT,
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
    prepare_general_input,
)
from tests.image_stub import STUB_CONFIG, StubDetector

needs_weights = pytest.mark.skipif(
    not all(
        path.is_file()
        for path in (
            CNNDETECTION_CHECKPOINT,
            GRAG2021_CHECKPOINT,
            COMMUNITY_FORENSICS_CHECKPOINT,
        )
    ),
    reason="needs the detector weights (python scripts/download_image_weights.py)",
)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def fused(p_gan: float, p_diff: float, p_general: float, **changes):
    logits = MemberLogits(logit(p_gan), logit(p_diff), logit(p_general))
    return fuse(logits, {**STUB_CONFIG, **changes})


def test_one_sure_member_is_enough_but_marked_as_unclear():
    """Blueprint: strong disagreement must be shown as an uncertain result."""
    result = fused(0.95, 0.10, 0.10)
    assert result.p_ai == pytest.approx(1 - 0.05 * 0.9 * 0.9)
    assert result.members_disagree
    assert result.member_gap == pytest.approx(0.85)
    assert result.confidence <= 0.35


def test_agreement_keeps_full_confidence():
    result = fused(0.9, 0.8, 0.7)
    assert not result.members_disagree
    assert result.p_ai == pytest.approx(1 - 0.1 * 0.2 * 0.3)
    assert result.confidence == pytest.approx(2 * result.p_ai - 1)


def test_calibration_uses_scale_and_bias():
    members = {
        "cnndetection": {"scale": 0.5, "bias": 5.0},
        "grag2021_ldm": {"scale": 1.0, "bias": 0.0},
        "community_forensics": {"scale": 2.0, "bias": -4.0},
    }
    config = {**STUB_CONFIG, "members": members}
    result = fuse(MemberLogits(-10.0, 0.0, 2.0), config)
    assert result.p_gan == pytest.approx(0.5)
    assert result.p_diffusion == pytest.approx(0.5)
    assert result.p_general == pytest.approx(0.5)


def test_final_calibration_keeps_the_order_of_images():
    plain = [fused(p, 0.2, 0.2) for p in (0.1, 0.5, 0.9)]
    shifted = [
        fused(p, 0.2, 0.2, fusion={"scale": 1.1, "bias": -2.7}) for p in (0.1, 0.5, 0.9)
    ]
    assert [r.p_ai for r in shifted] == sorted(r.p_ai for r in shifted)
    assert all(s.p_ai < p.p_ai for s, p in zip(shifted, plain))


@pytest.mark.parametrize("value,expected", [(-5000.0, 0.0), (5000.0, 1.0)])
def test_extreme_logits_do_not_overflow(value, expected):
    result = fuse(MemberLogits(value, value, value), STUB_CONFIG)
    assert result.p_ai == pytest.approx(expected)


def test_member_inputs():
    """Only the diffusion member never resamples; small sides stay as they are."""
    small, large = Image.new("RGB", (128, 200)), Image.new("RGB", (500, 300))
    assert prepare_gan_input(small).shape == (3, 256, 256)
    assert prepare_diffusion_input(small).shape == (3, 200, 128)
    assert prepare_gan_input(large).shape == (3, 256, 256)
    assert prepare_diffusion_input(large).shape == (3, 256, 256)
    for image in (small, large):
        assert prepare_general_input(image).shape == (3, 384, 384)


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
        assert alone.general == pytest.approx(expected.general, abs=1e-3)
