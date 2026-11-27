"""Comprehensive test suite for HealthTrack AI backend.

Validates:
- Every row of the error table
- Successful top-3 predictions with valid sorted confidences
- Symptom parsing edge cases ('no fever', duplicates, whitespace, mixed case)
- Missing model file (503 'Unable to predict conditions at this time')
- Raised inference errors (503 'Unable to predict conditions at this time')
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import backend.app.main as main_module
from backend.app.main import app
from backend.app.predictor import ConditionPredictor, PredictorError
from backend.app.symptoms import SYMPTOMS_VOCABULARY, parse_user_symptoms

client = TestClient(app)


# -----------------------------------------------------------------------------
# Unit Tests: Symptom Parsing & Edge Cases
# -----------------------------------------------------------------------------


def test_parse_symptoms_standard() -> None:
    """Test standard comma and newline-separated symptom parsing."""
    raw = "fever, cough\nfatigue"
    recognized, unrecognized = parse_user_symptoms(raw, SYMPTOMS_VOCABULARY)
    assert recognized == ["fever", "cough", "fatigue"]
    assert unrecognized == []


def test_parse_symptoms_case_and_whitespace() -> None:
    """Test case insensitivity, surrounding whitespace, and extra internal spaces."""
    raw = "   FEVER  ,   Cough   ,  Shortness   of  breath  "
    recognized, unrecognized = parse_user_symptoms(raw, SYMPTOMS_VOCABULARY)
    assert recognized == ["fever", "cough", "shortness of breath"]
    assert unrecognized == []


def test_parse_symptoms_deduplication() -> None:
    """Test that duplicate symptoms are collapsed while preserving order."""
    raw = "fever, cough, fever, FEVER, cough"
    recognized, unrecognized = parse_user_symptoms(raw, SYMPTOMS_VOCABULARY)
    assert recognized == ["fever", "cough"]


def test_parse_symptoms_no_substring_matching() -> None:
    """Verify strictly whole-phrase matching: 'no fever' must NOT match 'fever'."""
    raw = "no fever, headache, mild cough"
    recognized, unrecognized = parse_user_symptoms(raw, SYMPTOMS_VOCABULARY)
    assert "fever" not in recognized
    assert "no fever" in unrecognized
    assert "mild cough" in unrecognized
    assert "headache" in recognized


# -----------------------------------------------------------------------------
# Integration Tests: Error Table & Status Codes
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "empty_input",
    [
        "",
        "   ",
        "\n\t  ",
        "...,,,!!!???",
        " , ; : - ",
    ],
)
def test_predict_empty_or_punctuation_only_input(empty_input: str) -> None:
    """Missing, empty, whitespace-only or punctuation-only input -> 422 'Please enter at least one symptom'."""
    response = client.post("/api/predict", json={"symptoms": empty_input})
    assert response.status_code == 422
    assert response.json() == {"error": "Please enter at least one symptom"}


def test_predict_missing_symptoms_field() -> None:
    """Payload missing 'symptoms' field -> 422 'Please enter at least one symptom'."""
    response = client.post("/api/predict", json={})
    assert response.status_code == 422
    assert response.json() == {"error": "Please enter at least one symptom"}


def test_predict_malformed_request_body() -> None:
    """Malformed request (e.g. integer instead of string or invalid JSON structure) -> 422 'Invalid request'."""
    # Passing symptoms as a non-string type (e.g., list or integer)
    response = client.post("/api/predict", json={"symptoms": 12345})
    assert response.status_code == 422
    assert response.json() == {"error": "Invalid request"}


def test_predict_input_over_500_characters() -> None:
    """Input exceeding 500 characters -> 422 with clear length message."""
    long_symptoms = "fever, " * 100  # 700 chars
    response = client.post("/api/predict", json={"symptoms": long_symptoms})
    assert response.status_code == 422
    data = response.json()
    assert "exceeds maximum limit of 500 characters" in data["error"]


def test_predict_no_recognized_symptoms() -> None:
    """Input with symptoms completely outside vocabulary -> 422 'Unable to predict conditions at this time'."""
    response = client.post("/api/predict", json={"symptoms": "alien syndrome, space headache, laser burns"})
    assert response.status_code == 422
    assert response.json() == {"error": "Unable to predict conditions at this time"}


# -----------------------------------------------------------------------------
# Integration Tests: Successful Top-3 Predictions
# -----------------------------------------------------------------------------


def test_predict_success_top_3() -> None:
    """Valid symptoms -> 200 with top 3 conditions, sorted confidence scores in [0, 1]."""
    response = client.post("/api/predict", json={"symptoms": "fever, cough, chills, muscle aches"})
    assert response.status_code == 200
    data = response.json()

    assert "predictions" in data
    assert "recognized_symptoms" in data
    assert "unrecognized_symptoms" in data

    predictions = data["predictions"]
    assert len(predictions) == 3

    # Check confidences are valid probabilities between 0 and 1, sorted descending
    confidences = [p["confidence"] for p in predictions]
    for conf in confidences:
        assert 0.0 <= conf <= 1.0

    assert confidences == sorted(confidences, reverse=True)

    # Check recognized list matches input
    assert "fever" in data["recognized_symptoms"]
    assert "cough" in data["recognized_symptoms"]


def test_predict_success_with_mixed_known_and_unknown() -> None:
    """Input with both known and unknown symptoms correctly isolates them."""
    response = client.post(
        "/api/predict",
        json={"symptoms": "cough, sore throat, glowing eyes, alien itch"},
    )
    assert response.status_code == 200
    data = response.json()

    assert len(data["predictions"]) == 3
    assert set(data["recognized_symptoms"]) == {"cough", "sore throat"}
    assert set(data["unrecognized_symptoms"]) == {"glowing eyes", "alien itch"}


# -----------------------------------------------------------------------------
# Integration Tests: Model Missing or Inference Failure (503)
# -----------------------------------------------------------------------------


def test_predict_missing_model_file() -> None:
    """Model missing on disk -> 503 'Unable to predict conditions at this time'."""
    with patch.object(
        main_module,
        "get_predictor",
        side_effect=PredictorError("Model file not found: non_existent.joblib"),
    ):
        response = client.post("/api/predict", json={"symptoms": "fever, cough"})
        assert response.status_code == 503
        assert response.json() == {"error": "Unable to predict conditions at this time"}


def test_predict_inference_runtime_error() -> None:
    """Inference execution failure -> 503 'Unable to predict conditions at this time'."""
    mock_predictor = ConditionPredictor()
    with patch.object(
        mock_predictor,
        "predict_top_k",
        side_effect=PredictorError("Inference matrix dimension mismatch"),
    ):
        with patch.object(main_module, "get_predictor", return_value=mock_predictor):
            response = client.post("/api/predict", json={"symptoms": "fever, cough"})
            assert response.status_code == 503
            assert response.json() == {"error": "Unable to predict conditions at this time"}
