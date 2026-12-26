"""
test_predict.py — Unit tests for text-service

The rules around the model (threshold, windows, missing model) are tested with stand-ins.
The last test uses the trained model and is skipped where it is not present.
"""

from pathlib import Path
import sys

# Ensure services/text-service is importable
TEXT_SERVICE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TEXT_SERVICE_DIR))

# Clear any cached 'app' modules from other services
for mod in list(sys.modules.keys()):
    if mod == "app" or mod.startswith("app."):
        del sys.modules[mod]

from fastapi.testclient import TestClient
import pytest

from app.core import model as model_module
from app.core.model import DEFAULT_MODEL_PATH, TextDetector
from app.main import app
from app.schemas import TextDetectionResponse

HUMAN_TEXT = (
    "Yesterday afternoon, I went down to the local farmers market to pick up some fresh "
    "Honeycrisp apples, a loaf of sourdough cinnamon bread, and raw wildflower honey."
)


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def use_detector(monkeypatch):
    """Make the API use the given detector."""

    def use(detector):
        for module in ("app.api.detect", "app.api.health"):
            monkeypatch.setattr(sys.modules[module], "detector", detector)

    return use


@pytest.fixture
def missing(tmp_path) -> TextDetector:
    return TextDetector(str(tmp_path / "no-model"))


@pytest.fixture
def scored(missing, monkeypatch):
    """Detector with threshold 0.7 and a fixed AI score."""

    def with_score(score: float) -> TextDetector:
        missing.model = object()
        missing.threshold = 0.7
        monkeypatch.setattr(missing, "ai_probability", lambda text: score)
        return missing

    return with_score


@pytest.mark.parametrize(
    "score, label, confidence",
    [(0.9, "ai", 0.9), (0.7, "ai", 0.7), (0.69, "human", 0.31), (0.1, "human", 0.9)],
)
def test_label_follows_the_tuned_threshold(
    client, use_detector, scored, score, label, confidence
):
    """0.69 is above 0.5 but below the tuned threshold, so it is not marked as AI."""
    use_detector(scored(score))
    response = client.post("/detect", json={"text": HUMAN_TEXT})
    assert response.status_code == 200
    parsed = TextDetectionResponse(**response.json())
    assert parsed.label == label
    assert parsed.confidence == pytest.approx(confidence)
    assert parsed.ai_probability == pytest.approx(score)
    assert parsed.threshold == 0.7


def test_missing_model_is_reported_and_never_guessed(client, use_detector, missing):
    use_detector(missing)
    response = client.post("/detect", json={"text": HUMAN_TEXT})
    assert response.status_code == 503
    assert "No trained text model" in response.json()["detail"]
    health = client.get("/health")
    assert health.status_code == 503
    assert health.json()["model_loaded"] is False


def test_health_when_ready(client, use_detector, scored):
    use_detector(scored(0.5))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["threshold"] == 0.7


def test_empty_text_is_rejected(client):
    response = client.post("/detect", json={"text": "   "})
    assert response.status_code == 400
    assert "Text cannot be empty" in response.json()["detail"]


class CharTokenizer:
    """One token per character."""

    def __call__(self, text, add_special_tokens):
        return {"input_ids": list(range(len(text)))}

    def build_inputs_with_special_tokens(self, ids):
        return ids


@pytest.mark.parametrize(
    "length, sizes",
    [(10, [10]), (254, [254]), (400, [254, 146]), (300, [254, 254]), (9999, [254] * 8)],
)
def test_long_texts_are_read_in_windows(missing, length, sizes):
    missing.tokenizer = CharTokenizer()
    windows = missing._windows("x" * length)
    assert [len(w) for w in windows] == sizes
    if length <= model_module.MAX_WINDOWS * 254:
        assert windows[-1][-1] == length - 1  # the end of the text is read


@pytest.mark.skipif(
    not (DEFAULT_MODEL_PATH / "config.json").is_file(), reason="No trained model here"
)
def test_trained_model_is_deterministic_and_reads_long_texts():
    detector = TextDetector()
    assert detector.is_ready(), detector.error
    first, second = detector.predict(HUMAN_TEXT), detector.predict(HUMAN_TEXT)
    assert first == second
    assert len(detector.window_logits(HUMAN_TEXT * 12)) > 1
