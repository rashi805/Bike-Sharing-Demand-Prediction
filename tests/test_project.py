"""Functional tests for data validation, features, training, and inference."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from src.data_preprocessing import (
    DatasetValidationError,
    load_dataset,
    normalize_frame,
    validate_dataset,
)
from src.feature_engineering import MODEL_FEATURES, build_features
from src.model_training import build_preprocessor, chronological_split, train_models
from src.prediction import load_model, predict_rentals, validate_prediction_input

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "SeoulBikeData.csv"


class FixedModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        assert list(features.columns) == list(MODEL_FEATURES)
        return [self.value] * len(features)


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(DATA)


def valid_input(**overrides):
    row = {
        "date": pd.Timestamp("2018-06-15"),
        "hour": 8,
        "temperature_c": 22.0,
        "humidity_percent": 50,
        "wind_speed_mps": 1.2,
        "visibility_10m": 1800,
        "dew_point_temperature_c": 10.0,
        "solar_radiation_mj_m2": 1.0,
        "rainfall_mm": 0.0,
        "snowfall_cm": 0.0,
        "seasons": "Summer",
        "holiday": "No Holiday",
        "functioning_day": "Yes",
    }
    return {**row, **overrides}


def test_loads_cp1252_headers_and_parses_day_first_dates(dataset):
    assert dataset.shape == (8760, 14)
    assert dataset.loc[0, "date"] == pd.Timestamp("2017-12-01")
    assert dataset.loc[0, "temperature_c"] == pytest.approx(-5.2)


def test_daily_hourly_coverage_and_no_duplicates(dataset):
    coverage = dataset.groupby("date")["hour"].agg(["count", "nunique", "min", "max"])
    assert len(coverage) == 365
    assert (coverage["count"] == 24).all()
    assert (coverage["nunique"] == 24).all()
    assert dataset.duplicated().sum() == 0
    assert dataset.duplicated(["date", "hour"]).sum() == 0


def test_dataset_validation_rejects_duplicate_hours_and_unknown_categories(dataset):
    duplicate_hour = dataset.iloc[[0]].copy()
    duplicate_hour["rented_bike_count"] += 1
    with pytest.raises(DatasetValidationError, match="duplicate date-hour"):
        validate_dataset(pd.concat([dataset.iloc[:2], duplicate_hour], ignore_index=True))
    unknown_category = dataset.iloc[:2].copy()
    unknown_category.loc[0, "seasons"] = "Monsoon"
    with pytest.raises(DatasetValidationError, match="Unexpected categorical"):
        validate_dataset(unknown_category)


def test_feature_engineering_is_shared_and_never_uses_target(dataset):
    source = dataset.iloc[[100]].copy()
    generated = build_features(source)
    text_input = source.copy()
    text_input["date"] = text_input["date"].dt.strftime("%d/%m/%Y")
    assert list(generated.columns) == list(MODEL_FEATURES)
    pd.testing.assert_frame_equal(generated, build_features(text_input))
    assert "rented_bike_count" not in generated.columns
    hour_angle = 2 * np.pi * source.iloc[0]["hour"] / 24
    assert generated.iloc[0]["hour_sin"] == pytest.approx(np.sin(hour_angle))
    assert generated.iloc[0]["hour_cos"] == pytest.approx(np.cos(hour_angle))


def test_pipeline_one_hot_encoder_handles_unseen_category(dataset):
    incomplete = dataset.iloc[:48].copy()
    incomplete.loc[incomplete.index[0], "temperature_c"] = np.nan
    validated = validate_dataset(incomplete)
    training = build_features(validated)
    target = dataset.iloc[:48]["rented_bike_count"]
    model = Pipeline(
        [("preprocessor", build_preprocessor()), ("model", DummyRegressor())]
    ).fit(training, target)
    unseen = build_features(pd.DataFrame([valid_input(seasons="Monsoon")]))
    assert model.predict(unseen).shape == (1,)


def test_preprocessing_rejects_invalid_numeric_values(dataset):
    invalid = dataset.iloc[:2].copy()
    invalid["temperature_c"] = invalid["temperature_c"].astype(object)
    invalid.loc[invalid.index[0], "temperature_c"] = "not-a-number"
    with pytest.raises(DatasetValidationError, match="non-numeric"):
        validate_dataset(invalid)


def test_chronological_split_preserves_order_and_ratio(dataset):
    train, test = chronological_split(dataset)
    assert len(train) == 7008
    assert len(test) == 1752
    assert train["date"].max() < test["date"].min()
    assert train.iloc[-1]["hour"] == 23
    assert test.iloc[0]["hour"] == 0


def test_model_training_selects_using_cv_and_reports_holdout(dataset):
    subset = dataset.iloc[:240].copy()
    result = train_models(
        subset,
        cv_splits=2,
        model_names=("Dummy Regressor", "Decision Tree Regressor"),
    )
    assert set(result["comparison"]["model"]) == {
        "Dummy Regressor",
        "Decision Tree Regressor",
    }
    assert result["comparison"]["cv_mae"].notna().all()
    assert result["comparison"]["test_mae"].notna().all()
    assert len(result["predictions"]) == len(result["test"])
    assert result["best_name"] in set(result["comparison"]["model"])


def test_inference_validates_inputs_and_enforces_domain_rules():
    assert predict_rentals(FixedModel(34.6), valid_input()) == 35
    assert predict_rentals(FixedModel(999), valid_input(functioning_day="No")) == 0
    assert predict_rentals(FixedModel(-4), valid_input()) == 0
    with pytest.raises(DatasetValidationError, match="Hour"):
        validate_prediction_input(valid_input(hour=24))
    with pytest.raises(DatasetValidationError, match="seasons"):
        validate_prediction_input(valid_input(seasons="Monsoon"))
    with pytest.raises(DatasetValidationError, match="temperature_c"):
        validate_prediction_input(valid_input(temperature_c=51))


def test_serialized_model_can_be_reloaded_and_predicts(tmp_path, dataset):
    x_train = build_features(dataset.iloc[:48])
    y_train = dataset.iloc[:48]["rented_bike_count"]
    model = Pipeline(
        [("preprocessor", build_preprocessor()), ("model", DummyRegressor())]
    ).fit(x_train, y_train)
    artifact = tmp_path / "test-model.joblib"
    joblib.dump(model, artifact)
    loaded = load_model(artifact)
    assert predict_rentals(loaded, valid_input()) >= 0
    with pytest.raises(FileNotFoundError, match="not found"):
        load_model(tmp_path / "missing.joblib")


def test_preprocessing_reports_invalid_dates():
    invalid = pd.DataFrame(
        {
            "Date": ["2018-12-31"],
            "Rented Bike Count": [10],
            "Hour": [4],
            "Temperature(°C)": [12],
            "Humidity(%)": [50],
            "Wind speed (m/s)": [1.0],
            "Visibility (10m)": [1200],
            "Dew point temperature(°C)": [5],
            "Solar Radiation (MJ/m2)": [0],
            "Rainfall(mm)": [0],
            "Snowfall (cm)": [0],
            "Seasons": ["Winter"],
            "Holiday": ["No Holiday"],
            "Functioning Day": ["Yes"],
        }
    )
    with pytest.raises(DatasetValidationError, match="day/month/year"):
        normalize_frame(invalid)
