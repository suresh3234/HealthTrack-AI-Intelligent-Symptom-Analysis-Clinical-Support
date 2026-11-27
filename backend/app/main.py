"""HealthTrack AI Backend Application Entry Point.

Exposes POST /api/predict for symptom analysis with strict validation,
exact character-for-character error messages, and robust error handling.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.predictor import ConditionPredictor, PredictorError
from backend.app.schemas import (
    ConditionPrediction,
    ErrorResponse,
    PredictRequest,
    PredictResponse,
)
from backend.app.symptoms import SYMPTOMS_VOCABULARY, parse_user_symptoms

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("main")

app = FastAPI(
    title="HealthTrack AI API",
    description="Symptom analysis and health condition suggestion API",
    version="0.1.0",
)

# Global predictor instance
_predictor: ConditionPredictor | None = None


def get_predictor() -> ConditionPredictor:
    """Retrieve or lazily initialize the condition predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = ConditionPredictor()
    return _predictor


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Handle FastAPI/Pydantic validation errors with strict status codes and messages."""
    errors = exc.errors()
    for err in errors:
        loc = err.get("loc", ())
        err_type = err.get("type", "")
        # Check if symptoms field exceeded max length
        if "symptoms" in loc and ("string_too_long" in err_type or "too_long" in err_type):
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={"error": "Input exceeds maximum limit of 500 characters"},
            )
        # Check if symptoms field was completely missing
        if "symptoms" in loc and "missing" in err_type:
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={"error": "Please enter at least one symptom"},
            )

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Invalid request"},
    )


@app.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint to verify backend service readiness."""
    return {"status": "ok"}


@app.post(
    "/api/predict",
    response_model=PredictResponse,
    responses={
        422: {"model": ErrorResponse, "description": "Validation or prediction error"},
        503: {"model": ErrorResponse, "description": "Service unavailable / model error"},
    },
)
def predict_conditions(payload: PredictRequest) -> Any:
    """Analyze user symptoms and return top-3 matching health conditions."""
    raw_symptoms = payload.symptoms

    # 1. Check for missing, empty, whitespace-only or punctuation-only input
    # Strip any whitespace and punctuation
    stripped = re.sub(r"[\s\W_]+", "", raw_symptoms)
    if not stripped:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error": "Please enter at least one symptom"},
        )

    # 2. Parse symptoms and match strictly against vocabulary
    recognized, unrecognized = parse_user_symptoms(raw_symptoms, SYMPTOMS_VOCABULARY)

    # If no symptoms were recognized
    if not recognized:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error": "Unable to predict conditions at this time"},
        )

    # 3. Model inference
    try:
        predictor = get_predictor()
        predictions_raw = predictor.predict_top_k(recognized, k=3)
        predictions = [
            ConditionPrediction(
                condition=p["condition"],
                confidence=p["confidence"],
            )
            for p in predictions_raw
        ]
        return PredictResponse(
            predictions=predictions,
            recognized_symptoms=recognized,
            unrecognized_symptoms=unrecognized,
        )
    except PredictorError as err:
        logger.error("Predictor error encountered: %s", err)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "Unable to predict conditions at this time"},
        )
    except Exception as exc:
        logger.error("Unexpected prediction failure: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "Unable to predict conditions at this time"},
        )
