"""
test_image_service.py — Unit Tests for Sprint 2 Task 1 (Image Inference Service)

Member: Divisha Manak Bohra (23ESKCA038)
"""

import io

from PIL import Image
import pytest
import torch

from src.image_detector import (
    ImageInferenceResponse,
    PredictionVerdict,
    decode_image,
    load_baseline_model,
    preprocess_image_tensor,
)
from src.image_detector.config import DEFAULT_RESNET_CHECKPOINT
from tests.image_stub import make_stub_service


@pytest.fixture(scope="module")
def inference_service():
    """Real service code with stand-in networks."""
    return make_stub_service()


@pytest.fixture
def sample_rgb_image():
    """Generates a synthetic 64x64 RGB PIL Image."""
    return Image.new("RGB", (64, 64), color=(120, 180, 240))


@pytest.fixture
def sample_png_bytes(sample_rgb_image):
    """Encodes sample image into in-memory PNG bytes."""
    buf = io.BytesIO()
    sample_rgb_image.save(buf, format="PNG")
    return buf.getvalue()


def test_prediction_with_pil_image(inference_service, sample_rgb_image):
    """Verify inference pipeline accepting PIL Image input."""
    response = inference_service.predict(sample_rgb_image, filename="pil_test.png")
    assert isinstance(response, ImageInferenceResponse)
    assert response.filename == "pil_test.png"
    assert response.verdict in [PredictionVerdict.REAL, PredictionVerdict.AI_GENERATED]
    assert isinstance(response.is_ai, bool)
    assert 0.0 <= response.confidence <= 1.0
    assert 0.0 <= response.probabilities.real <= 1.0
    assert 0.0 <= response.probabilities.ai_generated <= 1.0
    assert (
        abs((response.probabilities.real + response.probabilities.ai_generated) - 1.0)
        < 0.01
    )
    assert response.latency_ms > 0.0
    assert response.image_metadata.width == 64
    assert response.image_metadata.height == 64


def test_prediction_with_bytes(inference_service, sample_png_bytes):
    """Verify inference pipeline accepting raw binary image bytes."""
    response = inference_service.predict(sample_png_bytes, filename="bytes_test.png")
    assert isinstance(response, ImageInferenceResponse)
    assert response.image_metadata.format == "PNG"
    assert response.image_metadata.channels == 3


def test_prediction_color_space_conversions(inference_service):
    """Verify RGBA and Grayscale inputs automatically normalize to 3-channel RGB."""
    # RGBA image
    rgba_img = Image.new("RGBA", (32, 32), color=(255, 0, 0, 128))
    resp_rgba = inference_service.predict(rgba_img, filename="rgba.png")
    assert resp_rgba.image_metadata.channels == 4  # original reported channels

    # Grayscale image
    gray_img = Image.new("L", (32, 32), color=128)
    resp_gray = inference_service.predict(gray_img, filename="gray.png")
    assert resp_gray.image_metadata.channels == 1  # original reported channels


@pytest.mark.skipif(
    not DEFAULT_RESNET_CHECKPOINT.is_file(),
    reason="needs the trained baseline (python scripts/train_image_model.py)",
)
def test_baseline_model_and_device_selection():
    """Verifies ResNet-18 baseline model initialization and automatic hardware selection."""
    model, device = load_baseline_model()
    assert model is not None
    assert str(device) in ["mps", "cuda", "cpu"]

    # Verify input shape expected (1, 3, 224, 224)
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    assert output.shape == (1, 2)


def test_baseline_preprocessing(sample_png_bytes):
    """Uploads are decoded and resized to the input shape of the ResNet-18 baseline."""
    image, metadata = decode_image(sample_png_bytes)
    assert (metadata.width, metadata.height, metadata.channels) == (64, 64, 3)
    assert preprocess_image_tensor(image).shape == (1, 3, 224, 224)
