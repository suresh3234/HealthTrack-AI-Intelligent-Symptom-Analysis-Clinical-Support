"""Symptom vocabulary and robust parsing utilities.

Loads canonical symptom vocabulary from condition_profiles.json.
Provides whole-phrase matching against user input strings.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PROFILES_PATH = Path(__file__).resolve().parent.parent / "ml" / "condition_profiles.json"


def load_symptoms_vocabulary(profiles_path: Path = PROFILES_PATH) -> list[str]:
    """Load canonical list of symptoms from condition profiles."""
    if not profiles_path.exists():
        raise FileNotFoundError(f"Condition profiles file not found: {profiles_path}")

    with open(profiles_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return list(data.get("symptoms", []))


SYMPTOMS_VOCABULARY: list[str] = load_symptoms_vocabulary()


def parse_user_symptoms(
    raw_input: str, vocabulary: list[str] = SYMPTOMS_VOCABULARY
) -> tuple[list[str], list[str]]:
    """Parse and normalize user symptom input.

    Rules:
    - Split on commas and newlines.
    - Trim whitespace, lowercase, and collapse multiple spaces.
    - Deduplicate while preserving original appearance order.
    - Match candidate phrases strictly against vocabulary by exact whole phrase.
      Substrings like 'no fever' must not match 'fever'.

    Args:
        raw_input: Unprocessed string from user.
        vocabulary: Canonical list of supported symptoms.

    Returns:
        tuple of (recognized_symptoms, unrecognized_symptoms).
    """
    vocab_set = set(vocabulary)

    # Split on commas and newlines
    tokens = re.split(r"[\r\n,]+", raw_input)

    seen = set()
    cleaned_tokens: list[str] = []

    for token in tokens:
        # Lowercase, strip punctuation and extra spaces
        # Collapse multiple internal spaces to a single space
        normalized = re.sub(r"\s+", " ", token).strip()
        if not normalized:
            continue
        # Strip trailing/leading punctuation that might linger (e.g., period, semicolon)
        normalized = re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", normalized).lower()
        if not normalized:
            continue
        if normalized not in seen:
            seen.add(normalized)
            cleaned_tokens.append(normalized)

    recognized: list[str] = []
    unrecognized: list[str] = []

    for token in cleaned_tokens:
        if token in vocab_set:
            recognized.append(token)
        else:
            unrecognized.append(token)

    return recognized, unrecognized
