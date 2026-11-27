"""Condition predictor service for HealthTrack AI.

Safely loads the trained BernoulliNB model bundle and provides top-3 condition
predictions with calibrated confidence scores.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger("predictor")

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "nb_model.joblib"


class PredictorError(Exception):
    """Raised when model loading or inference fails."""


class ConditionPredictor:
    """Encapsulates model bundle loading and inference."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self._bundle: dict[str, Any] | None = None
        self._load_model()

    def _load_model(self) -> None:
        """Load model bundle from disk."""
        if not self.model_path.exists():
            logger.error("Model bundle file missing at %s", self.model_path)
            raise PredictorError(f"Model file not found: {self.model_path}")

        try:
            bundle = joblib.load(self.model_path)
            if not isinstance(bundle, dict) or "model" not in bundle or "symptoms" not in bundle:
                raise ValueError("Invalid model bundle structure")
            self._bundle = bundle
            logger.info("Successfully loaded model bundle with %d symptoms", len(bundle["symptoms"]))
        except Exception as exc:
            logger.error("Failed to load model bundle: %s", exc)
            raise PredictorError(f"Failed to load model: {exc}") from exc

    @property
    def symptoms(self) -> list[str]:
        """Ordered list of symptoms expected by the model."""
        if self._bundle is None:
            raise PredictorError("Model is not loaded")
        return self._bundle["symptoms"]

    @property
    def classes(self) -> list[str]:
        """Class labels in model order."""
        if self._bundle is None:
            raise PredictorError("Model is not loaded")
        return self._bundle["classes"]

    def predict_top_k(
        self, recognized_symptoms: list[str], k: int = 3
    ) -> list[dict[str, float | str]]:
        """Predict top-k conditions based on recognized symptoms.

        Args:
            recognized_symptoms: List of user-provided symptoms present in vocabulary.
            k: Number of conditions to return (default 3).

        Returns:
            List of dicts containing 'condition' and 'confidence' (rounded to 4 decimals),
            sorted in descending order of confidence.
        """
        if self._bundle is None:
            raise PredictorError("Model is not loaded")

        if not recognized_symptoms:
            raise PredictorError("No recognized symptoms provided for inference")

        model = self._bundle["model"]
        feature_names = self._bundle["symptoms"]

        # Vectorize input according to exact feature ordering
        feature_map = {s: 1 for s in recognized_symptoms}
        vector = np.array([[feature_map.get(s, 0) for s in feature_names]], dtype=int)

        try:
            probabilities = model.predict_proba(vector)[0]
        except Exception as exc:
            logger.error("Inference execution failed: %s", exc)
            raise PredictorError(f"Inference execution failed: {exc}") from exc

        classes = model.classes_

        # Pair condition with probability
        paired = [
            {"condition": str(cls), "confidence": round(float(prob), 4)}
            for cls, prob in zip(classes, probabilities)
        ]

        # Sort descending by confidence
        sorted_predictions = sorted(paired, key=lambda x: x["confidence"], reverse=True)

        return sorted_predictions[:k]
