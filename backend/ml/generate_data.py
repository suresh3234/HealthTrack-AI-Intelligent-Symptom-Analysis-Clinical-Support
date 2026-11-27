"""Synthetic dataset generator for HealthTrack AI.

Samples binary symptom vectors per condition using defined probabilistic profiles.
Ensures zero empty-symptom rows, eliminates exact duplicates, and applies fixed seeds
for strict reproducibility.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_data")

RANDOM_SEED = 42
SAMPLES_PER_CONDITION = 300
PROFILES_PATH = Path(__file__).resolve().parent / "condition_profiles.json"
DATASET_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_CSV_PATH = DATASET_DIR / "symptoms_dataset.csv"


def load_profiles(profiles_file: Path = PROFILES_PATH) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Load symptom vocabulary and condition probability profiles from JSON."""
    if not profiles_file.exists():
        raise FileNotFoundError(f"Condition profiles file not found: {profiles_file}")

    with open(profiles_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    symptoms: list[str] = data["symptoms"]
    conditions: dict[str, dict[str, float]] = data["conditions"]
    return symptoms, conditions


def generate_dataset(
    symptoms: list[str],
    conditions: dict[str, dict[str, float]],
    samples_per_condition: int = SAMPLES_PER_CONDITION,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate synthetic binary symptom records per condition.

    Args:
        symptoms: Ordered list of all valid symptoms.
        conditions: Dictionary mapping condition names to symptom occurrence probabilities.
        samples_per_condition: Number of samples generated for each condition.
        seed: Random seed for deterministic reproducibility.

    Returns:
        Cleaned pandas DataFrame containing binary symptom features and 'condition' label.
    """
    rng = np.random.default_rng(seed)
    records: list[dict[str, int | str]] = []

    for condition_name, prob_map in conditions.items():
        # Baseline probability for unspecified symptoms (noise / incidental presentation)
        baseline_prob = 0.02
        probs = np.array([prob_map.get(s, baseline_prob) for s in symptoms])

        for _ in range(samples_per_condition):
            # Bernoulli trials for each symptom
            draws = rng.binomial(n=1, p=probs)

            # Ensure at least one symptom is present (simulate patient presenting with complaint)
            if np.sum(draws) == 0:
                # Force the symptom with the highest characteristic probability
                primary_idx = int(np.argmax(probs))
                draws[primary_idx] = 1

            record: dict[str, int | str] = {s: int(val) for s, val in zip(symptoms, draws)}
            record["condition"] = condition_name
            records.append(record)

    df = pd.DataFrame(records)

    initial_count = len(df)
    # Drop rows where all symptoms are 0 (safeguard)
    symptom_sum = df[symptoms].sum(axis=1)
    df = df[symptom_sum > 0].copy()

    # Drop exact duplicates to prevent leakage across train/test splits
    df = df.drop_duplicates(subset=symptoms + ["condition"]).reset_index(drop=True)
    deduped_count = len(df)

    logger.info(
        "Generated %d samples. Removed %d duplicates. Final sample count: %d.",
        initial_count,
        initial_count - deduped_count,
        deduped_count,
    )

    return df


def save_dataset(df: pd.DataFrame, output_path: Path = OUTPUT_CSV_PATH) -> None:
    """Persist the dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved dataset to %s", output_path)


def main() -> None:
    """Execute synthetic dataset generation pipeline."""
    symptoms, conditions = load_profiles()
    df = generate_dataset(symptoms, conditions)
    save_dataset(df)


if __name__ == "__main__":
    main()
