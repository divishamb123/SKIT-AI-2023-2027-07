"""
Text detector: a DeBERTa-v3 classifier fine-tuned on RAID (docs/text_finetuning.md).

The model folder comes from MODEL_PATH, or outputs/deberta-v3-base-finetuned next to the
app. Its decision.json holds the threshold chosen on validation data. Without a trained
model the service reports itself as not ready instead of answering with guesses.
"""

import json
import os
from pathlib import Path
from typing import List

import structlog
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.schemas import TextDetectionResponse

logger = structlog.get_logger()

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "outputs" / "deberta-v3-base-finetuned"
)
DECISION_FILE = "decision.json"
WINDOW_TOKENS = 256  # length used in training
MAX_WINDOWS = 8


class TextDetector:
    def __init__(self, model_path: str | None = None):
        path = model_path or os.getenv("MODEL_PATH", "").strip() or DEFAULT_MODEL_PATH
        self.model_path = Path(path)
        self.model_version = self.model_path.name
        self.threshold = 0.5
        self.model = None
        self.error: str | None = None
        try:
            if not (self.model_path / "config.json").is_file():
                raise FileNotFoundError("config.json")
            decision = self.model_path / DECISION_FILE
            if decision.is_file():
                self.threshold = float(json.loads(decision.read_text())["threshold"])
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, use_fast=False, local_files_only=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path, local_files_only=True
            ).eval()
            logger.info("model_loaded", path=str(path), threshold=self.threshold)
        except (OSError, ValueError, KeyError) as exc:
            self.error = (
                f"No trained text model found ({self.model_path.name}). "
                "See docs/text_finetuning.md."
            )
            logger.warning("model_not_loaded", path=str(path), error=str(exc))

    def is_ready(self) -> bool:
        return self.model is not None

    def health(self) -> dict:
        if not self.is_ready():
            return {"status": "degraded", "model_loaded": False, "error": self.error}
        return {
            "status": "ok",
            "model_loaded": True,
            "model_version": self.model_version,
            "threshold": self.threshold,
        }

    def _windows(self, text: str) -> List[List[int]]:
        """Token windows covering the text, at most MAX_WINDOWS from its start."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        size = WINDOW_TOKENS - 2
        parts = [ids[i : i + size] for i in range(0, len(ids), size)][:MAX_WINDOWS]
        # A short last part says little by itself, so judge it with the text before it.
        if len(parts) > 1 and len(parts[-1]) < size // 2:
            end = (len(parts) - 1) * size + len(parts[-1])
            parts[-1] = ids[end - size : end]
        return [self.tokenizer.build_inputs_with_special_tokens(p) for p in parts]

    def window_logits(self, text: str) -> torch.Tensor:
        """AI logit minus human logit for each window of the text."""
        if self.model is None:
            raise RuntimeError(self.error)
        batch = self.tokenizer.pad(
            {"input_ids": self._windows(text)}, return_tensors="pt"
        ).to(self.model.device)
        with torch.no_grad():
            logits = self.model(**batch).logits
        return (logits[:, 1] - logits[:, 0]).cpu()

    def ai_probability(self, text: str) -> float:
        return float(self.window_logits(text).mean().sigmoid())

    def predict(self, text: str) -> TextDetectionResponse:
        score = self.ai_probability(text)
        is_ai = score >= self.threshold
        return TextDetectionResponse(
            label="ai" if is_ai else "human",
            confidence=score if is_ai else 1.0 - score,
            ai_probability=score,
            threshold=self.threshold,
            model_version=self.model_version,
        )


# Loaded once at startup
detector = TextDetector()
