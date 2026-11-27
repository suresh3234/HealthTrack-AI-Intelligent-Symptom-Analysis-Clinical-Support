"""HealthTrack AI Pydantic Schemas."""
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Request payload for symptom prediction."""
    symptoms: str = Field(..., max_length=500)


class ConditionPrediction(BaseModel):
    """Predicted condition with confidence score."""
    condition: str
    confidence: float


class PredictResponse(BaseModel):
    """Response payload for condition predictions."""
    predictions: list[ConditionPrediction]
    recognized_symptoms: list[str]
    unrecognized_symptoms: list[str]


class ErrorResponse(BaseModel):
    """Unified error response model."""
    error: str
