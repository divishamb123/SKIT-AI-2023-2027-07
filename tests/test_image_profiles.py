"""
test_image_profiles.py — Ensemble, thresholds and API working together

Sprint 3 (Accuracy Optimisation) — Member: Divisha Manak Bohra (23ESKCA038)

Uses the stand-in networks from image_stub.py, so it runs without the weights.
"""

import base64

from fastapi.testclient import TestClient
import pytest

from src.image_detector import api, config, ensemble
from src.image_detector.config import MODEL_VERSION_ENSEMBLE
from src.image_detector.service import ImageDetectionService, UnknownProfileError
from tests.image_stub import image_bytes, make_stub_service

RED, BLUE = image_bytes((255, 0, 0)), image_bytes((0, 0, 255))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "_service", make_stub_service())
    return TestClient(api.create_app())


def test_service_reports_every_member():
    result = make_stub_service().predict(RED)
    assert result.model_version == MODEL_VERSION_ENSEMBLE
    assert result.is_ai
    names = [m.model_name for m in result.ensemble_metadata.submodels]
    assert names == ["cnndetection", "grag2021_ldm", "community_forensics"]
    total = result.probabilities.real + result.probabilities.ai_generated
    assert total == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("profile,tau", [("high_precision", 0.9), ("high_recall", 0.1)])
def test_profile_sets_the_threshold(profile, tau):
    result = make_stub_service().predict(RED, profile=profile)
    assert result.calibration.profile == profile
    assert result.calibration.operating_threshold == tau


def test_explicit_threshold_wins_over_profile():
    result = make_stub_service().predict(RED, threshold=0.735, profile="high_recall")
    assert result.calibration.profile == "custom"
    assert result.calibration.operating_threshold == 0.735


def test_unknown_profile_is_rejected(client):
    with pytest.raises(UnknownProfileError):
        make_stub_service().predict(RED, profile="typo")
    response = client.post(
        "/api/detect/image?profile=typo", files={"file": ("a.png", RED, "image/png")}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["error_code"] == "UNKNOWN_PROFILE"


def test_profiles_endpoint(client):
    data = client.get("/api/detect/image/profiles").json()
    assert data["fitted_on"] == "test fixture"
    assert data["profiles"]["high_precision"]["optimal_threshold"] == 0.9
    assert data["profiles"]["balanced"]["expected_fpr"] == 0.1


def test_base64_endpoint_uses_the_profile(client):
    payload = {"image_data": base64.b64encode(BLUE).decode(), "filename": "b.png"}
    data = client.post("/api/detect/image/base64?profile=balanced", json=payload).json()
    assert data["verdict"] == "REAL"
    assert data["calibration"]["profile"] == "balanced"


def test_batch_applies_single_image_checks_per_item(client):
    """A 32x32 image fails alone and must also fail inside a batch, with its index."""
    small = image_bytes(size=(32, 32))
    files = [
        ("files", (name, content, "image/png"))
        for name, content in [("a.png", RED), ("small.png", small), ("b.png", BLUE)]
    ]
    data = client.post("/api/detect/image/batch", files=files).json()
    assert [r["filename"] for r in data["results"]] == ["a.png", "b.png"]
    assert [(e["index"], e["error_code"]) for e in data["errors"]] == [
        (1, "DIMENSION_TOO_SMALL")
    ]
    assert data["summary"]["total_submitted"] == 3


def test_missing_weights_answer_503(monkeypatch, tmp_path):
    """The service must refuse to score rather than invent a result."""
    monkeypatch.setattr(api, "_service", None)
    monkeypatch.setattr(config, "ENSEMBLE_CONFIG_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(
        ensemble,
        "load_ensemble_config",
        lambda: config.load_ensemble_config(tmp_path / "absent.json"),
    )
    client = TestClient(api.create_app())
    files = {"file": ("a.png", RED, "image/png")}
    for response in (
        client.post("/api/detect/image", files=files),
        client.get("/internal/health"),
        client.get("/api/detect/image/profiles"),
    ):
        assert response.status_code == 503
        assert response.json()["detail"]["error_code"] == "MODEL_NOT_READY"


def test_baseline_needs_its_own_checkpoint(tmp_path):
    with pytest.raises(config.ModelNotReadyError):
        ImageDetectionService(
            enable_ensemble=False, checkpoint_path=tmp_path / "absent.pth"
        )
