"""Validated single-row inference through the saved training pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_preprocessing import (
    CATEGORY_VALUES,
    CATEGORICAL_COLUMNS,
    DATE_COLUMN,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    DatasetValidationError,
)
from src.feature_engineering import build_features


def validate_prediction_input(values: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Check all required prediction fields and enforce the known input domain."""
    frame = values.copy() if isinstance(values, pd.DataFrame) else pd.DataFrame([values])
    required = {DATE_COLUMN, *NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing or len(frame) != 1:
        raise DatasetValidationError(f"Provide exactly one prediction row; missing fields: {missing}.")
    try:
        frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="raise")
        for column in NUMERIC_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(f"Prediction inputs contain an invalid date or number: {exc}") from exc
    if not frame["hour"].between(0, 23).all():
        raise DatasetValidationError("Hour must be between 0 and 23.")
    ranges = {
        "temperature_c": (-30, 50),
        "humidity_percent": (0, 100),
        "wind_speed_mps": (0, 20),
        "visibility_10m": (0, 2000),
        "dew_point_temperature_c": (-40, 40),
        "solar_radiation_mj_m2": (0, 5),
        "rainfall_mm": (0, 100),
        "snowfall_cm": (0, 50),
    }
    for column, (minimum, maximum) in ranges.items():
        if not frame[column].between(minimum, maximum).all():
            raise DatasetValidationError(
                f"{column} must be in the supported range {minimum} to {maximum}."
            )
    for column, allowed in CATEGORY_VALUES.items():
        if frame[column].isna().any() or not frame[column].astype(str).isin(allowed).all():
            raise DatasetValidationError(
                f"{column} must be one of: {', '.join(allowed)}."
            )
    return frame.reset_index(drop=True)


def predict_rentals(model: Any, values: dict[str, Any] | pd.DataFrame) -> int:
    """Return a non-negative integer; non-functioning days always have zero rentals."""
    validated = validate_prediction_input(values)
    if validated.loc[0, "functioning_day"] == "No":
        return 0
    prediction = float(model.predict(build_features(validated))[0])
    if not pd.notna(prediction):
        raise RuntimeError("The trained model returned a non-finite prediction.")
    return max(0, int(round(prediction)))


def load_model(path: str | Path) -> Any:
    """Load the serialized model, reporting missing or unreadable artifacts clearly."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {source}. Run `python -m src.model_training` first."
        )
    try:
        return joblib.load(source)
    except (OSError, EOFError, ValueError) as exc:
        raise RuntimeError(f"Unable to load the trained model at {source}: {exc}") from exc
