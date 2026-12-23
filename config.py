"""Paths and settings. Everything the build writes lives under one directory."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def home() -> Path:
    # Read on every call so tests and throwaway runs can point somewhere else.
    return Path(os.environ.get("FRAUD_HOME") or ROOT / "instance")


def db_path() -> Path:
    return home() / "fraud.db"


def model_path() -> Path:
    return home() / "model.joblib"


# Rules can raise a score but never lower it; this caps how far rules alone can push it.
RULE_INFLUENCE = 0.6
TRAIN_FRACTION = 0.6
VALIDATION_FRACTION = 0.2  # the remaining, most recent, 20% is the test period
