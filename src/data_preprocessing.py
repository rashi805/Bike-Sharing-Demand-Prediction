"""Loading, normalizing, and validating the supplied hourly bike dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATE_COLUMN = "date"
TARGET_COLUMN = "rented_bike_count"
NUMERIC_COLUMNS = (
    "hour",
    "temperature_c",
    "humidity_percent",
    "wind_speed_mps",
    "visibility_10m",
    "dew_point_temperature_c",
    "solar_radiation_mj_m2",
    "rainfall_mm",
    "snowfall_cm",
)
CATEGORICAL_COLUMNS = ("seasons", "holiday", "functioning_day")
REQUIRED_COLUMNS = (DATE_COLUMN, TARGET_COLUMN, *NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS)
CATEGORY_VALUES = {
    "seasons": ("Spring", "Summer", "Autumn", "Winter"),
    "holiday": ("Holiday", "No Holiday"),
    "functioning_day": ("Yes", "No"),
}
_COLUMN_ALIASES = {
    "date": DATE_COLUMN,
    "rented bike count": TARGET_COLUMN,
    TARGET_COLUMN: TARGET_COLUMN,
    "hour": "hour",
    "temperature(°c)": "temperature_c",
    "temperature(�c)": "temperature_c",
    "temperature(c)": "temperature_c",
    "temperature_c": "temperature_c",
    "humidity(%)": "humidity_percent",
    "humidity_percent": "humidity_percent",
    "wind speed (m/s)": "wind_speed_mps",
    "wind_speed_mps": "wind_speed_mps",
    "visibility (10m)": "visibility_10m",
    "visibility_10m": "visibility_10m",
    "dew point temperature(°c)": "dew_point_temperature_c",
    "dew point temperature(�c)": "dew_point_temperature_c",
    "dew_point_temperature_c": "dew_point_temperature_c",
    "solar radiation (mj/m2)": "solar_radiation_mj_m2",
    "solar_radiation_mj_m2": "solar_radiation_mj_m2",
    "rainfall(mm)": "rainfall_mm",
    "rainfall_mm": "rainfall_mm",
    "snowfall (cm)": "snowfall_cm",
    "snowfall_cm": "snowfall_cm",
    "seasons": "seasons",
    "holiday": "holiday",
    "functioning day": "functioning_day",
    "functioning_day": "functioning_day",
}


class DatasetValidationError(ValueError):
    """Raised when source data cannot safely be used for training or prediction."""


def standardize_column_names(columns: list[object] | pd.Index) -> list[str]:
    """Map the known source headers to stable names, including mojibake variants."""
    standardized = []
    for column in columns:
        normalized = str(column).strip().lower().replace("\ufeff", "")
        canonical = _COLUMN_ALIASES.get(normalized)
        if canonical is None:
            raise DatasetValidationError(f"Unexpected dataset column: {column!r}.")
        standardized.append(canonical)
    if len(set(standardized)) != len(standardized):
        raise DatasetValidationError("Multiple source columns map to the same standardized name.")
    return standardized


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Standardize headers and parse dates without silently discarding rows."""
    normalized = frame.copy()
    normalized.columns = standardize_column_names(normalized.columns)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(normalized.columns))
    extra_columns = sorted(set(normalized.columns) - set(REQUIRED_COLUMNS))
    if missing_columns or extra_columns:
        raise DatasetValidationError(
            f"Dataset schema mismatch; missing={missing_columns}, unexpected={extra_columns}."
        )
    try:
        normalized[DATE_COLUMN] = pd.to_datetime(
            normalized[DATE_COLUMN], format="%d/%m/%Y", errors="raise"
        )
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(
            "The Date column must contain valid day/month/year dates."
        ) from exc
    for column in (*NUMERIC_COLUMNS, TARGET_COLUMN):
        source = normalized[column]
        converted = pd.to_numeric(source, errors="coerce")
        invalid = source.notna() & converted.isna()
        if invalid.any():
            raise DatasetValidationError(
                f"Column {column!r} contains non-numeric values at rows "
                f"{invalid[invalid].index[:5].tolist()}."
            )
        normalized[column] = converted
    for column in CATEGORICAL_COLUMNS:
        normalized[column] = normalized[column].astype("string").str.strip()
    return normalized.loc[:, REQUIRED_COLUMNS]


def validate_dataset(frame: pd.DataFrame, *, strict_categories: bool = True) -> pd.DataFrame:
    """Validate schema, values, missing data, duplicates, and core domain constraints."""
    normalized = normalize_frame(frame)
    if normalized.empty:
        raise DatasetValidationError("The dataset contains no observations.")
    mandatory_values = (DATE_COLUMN, TARGET_COLUMN, "hour")
    missing_mandatory = normalized.loc[:, mandatory_values].isna().sum()
    missing_mandatory = missing_mandatory[missing_mandatory > 0]
    if not missing_mandatory.empty:
        raise DatasetValidationError(
            f"Missing required dates, hours, or rental targets: {missing_mandatory.to_dict()}."
        )
    invalid_hours = ~normalized["hour"].between(0, 23)
    if invalid_hours.any():
        raise DatasetValidationError("Hour values must be between 0 and 23.")
    target = normalized[TARGET_COLUMN]
    if (target < 0).any() or (target % 1 != 0).any():
        raise DatasetValidationError("Rental counts must be non-negative whole numbers.")
    numeric_ranges = {
        "temperature_c": (-80, 60),
        "humidity_percent": (0, 100),
        "wind_speed_mps": (0, 100),
        "visibility_10m": (0, 2000),
        "dew_point_temperature_c": (-100, 60),
        "solar_radiation_mj_m2": (0, 24),
        "rainfall_mm": (0, 500),
        "snowfall_cm": (0, 100),
    }
    for column, (minimum, maximum) in numeric_ranges.items():
        values = normalized[column].dropna()
        if not values.between(minimum, maximum).all():
            raise DatasetValidationError(
                f"{column} values must be between {minimum} and {maximum}."
            )
    invalid_categories = {
        column: sorted(set(normalized[column].astype(str)) - set(allowed))
        for column, allowed in CATEGORY_VALUES.items()
        if set(normalized[column].astype(str)) - set(allowed)
    }
    if strict_categories and invalid_categories:
        raise DatasetValidationError(f"Unexpected categorical values: {invalid_categories}.")
    duplicates = normalized.duplicated()
    if duplicates.any():
        raise DatasetValidationError(f"Found {int(duplicates.sum())} duplicate observations.")
    duplicate_hours = normalized.duplicated([DATE_COLUMN, "hour"])
    if duplicate_hours.any():
        raise DatasetValidationError(
            f"Found {int(duplicate_hours.sum())} duplicate date-hour observations."
        )
    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(normalized[column]):
            raise DatasetValidationError(f"Column {column!r} must be numeric.")
    return normalized.sort_values([DATE_COLUMN, "hour"], kind="stable").reset_index(drop=True)


def load_dataset(path: str | Path, *, strict_categories: bool = True) -> pd.DataFrame:
    """Load the supplied CSV, trying UTF-8 BOM and Windows-1252 encodings."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Bike-sharing dataset not found: {source}")
    errors = []
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            return validate_dataset(
                pd.read_csv(source, encoding=encoding), strict_categories=strict_categories
            )
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise DatasetValidationError(
        f"Unable to decode the dataset using supported encodings: {'; '.join(errors)}."
    )
