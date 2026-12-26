from typing import Any, Literal
from pydantic import BaseModel, Field


class TextDetectionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The text to analyze")


class TextDetectionResponse(BaseModel):
    label: Literal["ai", "human"]
    confidence: float
    ai_probability: float | None = None
    threshold: float | None = None
    model_version: str


AudioThresholdModeName = Literal["balanced", "high_security", "forensic"]


class AudioThresholdProfileSchema(BaseModel):
    mode: AudioThresholdModeName
    threshold: float
    description: str
    target_metric: str


class AudioThresholdProfilesResponse(BaseModel):
    default_mode: AudioThresholdModeName
    temperature: float
    eer_reference: dict[str, Any]
    profiles: dict[str, AudioThresholdProfileSchema]
