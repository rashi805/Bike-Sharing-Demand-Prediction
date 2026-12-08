"""Chronological model selection, holdout evaluation, and artifact generation."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.dummy import DummyRegressor

from src.data_preprocessing import (
    CATEGORICAL_COLUMNS,
    DATE_COLUMN,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    load_dataset,
)
from src.evaluation import regression_metrics, save_evaluation_figures, write_json
from src.feature_engineering import ENGINEERED_COLUMNS, MODEL_FEATURES, build_features

RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"
MODEL_NAMES = (
    "Dummy Regressor",
    "Linear Regression",
    "Decision Tree Regressor",
    "Random Forest Regressor",
    "Gradient Boosting Regressor",
    "HistGradientBoosting Regressor",
)


def build_preprocessor() -> ColumnTransformer:
    """Create training-only imputers and categorical encoding in one pipeline."""
    numeric_features = [*NUMERIC_COLUMNS, *ENGINEERED_COLUMNS]
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(CATEGORICAL_COLUMNS),
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_estimators(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return the six requested regression estimators with fixed seeds."""
    return {
        "Dummy Regressor": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=18, min_samples_leaf=3, random_state=random_state
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=120,
            min_samples_leaf=2,
            max_features=0.8,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=110, learning_rate=0.06, max_depth=3, random_state=random_state
        ),
        "HistGradientBoosting Regressor": HistGradientBoostingRegressor(
            max_iter=160,
            learning_rate=0.08,
            max_leaf_nodes=31,
            random_state=random_state,
        ),
    }


def chronological_split(
    frame: pd.DataFrame, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split sorted hourly records without shuffling or consulting holdout scores."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    ordered = frame.sort_values([DATE_COLUMN, "hour"], kind="stable").reset_index(drop=True)
    split_at = int(len(ordered) * (1 - test_fraction))
    if split_at < 2 or split_at >= len(ordered):
        raise ValueError("The chronological split must leave training and test observations.")
    return ordered.iloc[:split_at].copy(), ordered.iloc[split_at:].copy()


def _period_metadata(frame: pd.DataFrame) -> dict[str, Any]:
    timestamps = frame[DATE_COLUMN] + pd.to_timedelta(frame["hour"], unit="h")
    return {
        "start": timestamps.min().isoformat(),
        "end": timestamps.max().isoformat(),
        "records": int(len(frame)),
    }


def _cross_validation(
    estimator: Any, x_train: pd.DataFrame, y_train: pd.Series, n_splits: int
) -> dict[str, float]:
    splits = min(n_splits, max(2, len(x_train) // 500))
    splitter = TimeSeriesSplit(n_splits=splits)
    scoring = {
        "mae": make_scorer(mean_absolute_error, greater_is_better=False),
        "mse": "neg_mean_squared_error",
        "r2": "r2",
    }
    results = cross_validate(
        Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)]),
        x_train,
        y_train,
        cv=splitter,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )
    mae = -results["test_mae"]
    mse = -results["test_mse"]
    return {
        "cv_mae": float(np.mean(mae)),
        "cv_mse": float(np.mean(mse)),
        "cv_rmse": float(np.sqrt(np.mean(mse))),
        "cv_r2": float(np.mean(results["test_r2"])),
    }


def train_models(
    frame: pd.DataFrame,
    *,
    random_state: int = RANDOM_STATE,
    cv_splits: int = 3,
    model_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Select by training-only expanding-window CV, then score the holdout once."""
    train, test = chronological_split(frame)
    x_train = build_features(train)
    x_test = build_features(test)
    y_train = train[TARGET_COLUMN].astype(float)
    y_test = test[TARGET_COLUMN].astype(float)
    estimators = build_estimators(random_state)
    selected_names = model_names or MODEL_NAMES
    unknown_names = sorted(set(selected_names) - set(estimators))
    if unknown_names:
        raise ValueError(f"Unknown model names: {unknown_names}.")

    fitted: dict[str, Pipeline] = {}
    rows = []
    predictions: dict[str, np.ndarray] = {}
    for model_name in selected_names:
        estimator = estimators[model_name]
        cv_metrics = _cross_validation(estimator, x_train, y_train, cv_splits)
        pipeline = Pipeline(
            [("preprocessor", build_preprocessor()), ("model", estimator)]
        )
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)
        fitted[model_name] = pipeline
        predictions[model_name] = y_pred
        rows.append(
            {
                "model": model_name,
                **cv_metrics,
                **{f"test_{key}": value for key, value in regression_metrics(y_test, y_pred).items()},
            }
        )
    comparison = pd.DataFrame(rows).sort_values(
        ["cv_mae", "model"], ascending=True, kind="stable"
    ).reset_index(drop=True)
    best_name = str(comparison.iloc[0]["model"])
    return {
        "train": train,
        "test": test,
        "y_test": y_test,
        "comparison": comparison,
        "best_name": best_name,
        "best_pipeline": fitted[best_name],
        "predictions": predictions[best_name],
        "all_predictions": predictions,
        "fitted_models": fitted,
        "feature_names": list(MODEL_FEATURES),
    }


def _save_feature_importance(pipeline: Pipeline, output: Path, model_name: str) -> None:
    estimator = pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importance = pd.Series(estimator.feature_importances_, index=names).sort_values().tail(18)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=importance.values, y=importance.index, ax=ax, color="#247ba0")
    ax.set(
        title=f"{model_name}: training feature importance",
        xlabel="Split-based importance",
        ylabel="",
    )
    fig.tight_layout()
    fig.savefig(output / "feature_importance.png", dpi=150)
    plt.close(fig)


def _data_quality_report(frame: pd.DataFrame, output: Path) -> dict[str, Any]:
    dates = frame[DATE_COLUMN]
    daily = frame.groupby(DATE_COLUMN)["hour"].agg(["count", "nunique", "min", "max"])
    expected_dates = pd.date_range(dates.min(), dates.max(), freq="D")
    missing_days = expected_dates.difference(pd.DatetimeIndex(daily.index))
    complete_days = (daily["count"].eq(24) & daily["nunique"].eq(24) & daily["min"].eq(0) & daily["max"].eq(23))
    date_hour_dupes = int(frame.duplicated([DATE_COLUMN, "hour"]).sum())
    report = {
        "dataset_file": "data/SeoulBikeData.csv",
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "column_names": list(frame.columns),
        "date_start": dates.min().date().isoformat(),
        "date_end": dates.max().date().isoformat(),
        "unique_dates": int(dates.nunique()),
        "expected_dates": int(len(expected_dates)),
        "dates_with_24_unique_hours": int(complete_days.sum()),
        "missing_dates": [day.date().isoformat() for day in missing_days],
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_date_hour_records": date_hour_dupes,
        "missing_values": {key: int(value) for key, value in frame.isna().sum().items()},
        "target": {
            "minimum": int(frame[TARGET_COLUMN].min()),
            "maximum": int(frame[TARGET_COLUMN].max()),
            "mean": float(frame[TARGET_COLUMN].mean()),
            "median": float(frame[TARGET_COLUMN].median()),
            "total_rentals": int(frame[TARGET_COLUMN].sum()),
        },
        "categorical_values": {
            column: sorted(frame[column].astype(str).unique().tolist())
            for column in CATEGORICAL_COLUMNS
        },
        "numeric_summary": frame.select_dtypes(include="number").describe().to_dict(),
        "target_correlations": frame.select_dtypes(include="number")
        .corr()[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .to_dict(),
    }
    write_json(output / "data_quality_report.json", report)
    return report


def run_training(
    dataset_path: str | Path | None = None,
    project_root: str | Path | None = None,
    *,
    cv_splits: int = 3,
    random_state: int = RANDOM_STATE,
    model_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Train, evaluate, and persist the selected pipeline and truthful reports."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    source = Path(dataset_path) if dataset_path else root / "data" / "SeoulBikeData.csv"
    reports = root / "reports"
    figures = reports / "figures"
    artifacts = root / "artifacts"
    figures.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(source)
    quality = _data_quality_report(frame, reports)
    trained = train_models(
        frame, random_state=random_state, cv_splits=cv_splits, model_names=model_names
    )
    trained["comparison"].to_csv(reports / "model_comparison.csv", index=False)
    save_evaluation_figures(
        trained["y_test"],
        trained["predictions"],
        trained["comparison"],
        figures,
    )
    supported_models = [
        name
        for name, pipeline in trained["fitted_models"].items()
        if hasattr(pipeline.named_steps["model"], "feature_importances_")
    ]
    importance_model = (
        trained["comparison"].set_index("model").loc[supported_models, "cv_mae"].idxmin()
        if supported_models
        else None
    )
    if importance_model:
        _save_feature_importance(
            trained["fitted_models"][importance_model], figures, importance_model
        )
    model_path = artifacts / "best_model.joblib"
    joblib.dump(trained["best_pipeline"], model_path)
    training = trained["train"]
    testing = trained["test"]
    selected_metrics = {
        key.removeprefix("test_"): float(value)
        for key, value in trained["comparison"]
        .set_index("model")
        .loc[trained["best_name"]]
        .items()
        if key.startswith("test_")
    }
    cv_row = trained["comparison"].set_index("model").loc[trained["best_name"]]
    metadata = {
        "model_name": trained["best_name"],
        "feature_importance_model": importance_model,
        "model_version": MODEL_VERSION,
        "training_date": date.today().isoformat(),
        "selection_metric": "lowest mean MAE across expanding-window TimeSeriesSplit folds on training data",
        "cross_validation_metrics": {
            key.removeprefix("cv_"): float(cv_row[key])
            for key in ("cv_mae", "cv_mse", "cv_rmse", "cv_r2")
        },
        "evaluation_metrics": selected_metrics,
        "feature_names": trained["feature_names"],
        "target_name": TARGET_COLUMN,
        "training_period": _period_metadata(training),
        "test_period": _period_metadata(testing),
        "dataset_dimensions": {"rows": quality["rows"], "columns": quality["columns"]},
        "random_state": random_state,
        "cross_validation_splits": cv_splits,
        "random_shuffle": False,
        "trained_on_full_dataset": False,
    }
    write_json(artifacts / "model_metadata.json", metadata)
    write_json(
        reports / "model_evaluation.json",
        {
            "selected_model": trained["best_name"],
            "selection_basis": metadata["selection_metric"],
            "cross_validation_metrics": metadata["cross_validation_metrics"],
            "untouched_chronological_test_metrics": selected_metrics,
            "test_period": metadata["test_period"],
            "metric_notes": {
                "mae": "Average absolute error in rentals; easier to interpret than squared errors.",
                "mse": "Mean squared error; gives larger residuals more weight.",
                "rmse": "Square root of MSE, in rentals, and sensitive to large errors.",
                "r2": "Relative variance explained versus a constant-mean baseline; can be negative and is not a percent accuracy.",
            },
            "model_comparison": trained["comparison"].to_dict(orient="records"),
        },
    )
    print(f"Dataset: {quality['rows']} rows x {quality['columns']} columns")
    print(f"Training: {len(training)} records through {_period_metadata(training)['end']}")
    print(f"Holdout:  {len(testing)} records from {_period_metadata(testing)['start']}")
    print(f"Selected by training CV MAE: {trained['best_name']}")
    print(trained["comparison"].to_string(index=False))
    print(f"Saved model: {model_path}")
    return {"metadata": metadata, "comparison": trained["comparison"], "frame": frame}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Override the default dataset path.")
    parser.add_argument("--cv-splits", type=int, default=3)
    args = parser.parse_args()
    run_training(dataset_path=args.dataset, cv_splits=args.cv_splits)


if __name__ == "__main__":
    main()
