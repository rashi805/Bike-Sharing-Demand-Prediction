"""Regression metrics and diagnostic visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style="whitegrid", palette="deep")


def regression_metrics(actual: Any, predicted: Any) -> dict[str, float]:
    """Compute standard regression metrics (not classification accuracy)."""
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    mse = float(mean_squared_error(actual_array, predicted_array))
    return {
        "mae": float(mean_absolute_error(actual_array, predicted_array)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(actual_array, predicted_array)),
    }


def save_evaluation_figures(
    actual: Any,
    predicted: Any,
    comparison: pd.DataFrame,
    directory: str | Path,
) -> None:
    """Write holdout, residual, and model-comparison plots to the reports folder."""
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(actual_values, predicted_values, alpha=0.28, s=12, color="#247ba0")
    edge = max(float(actual_values.max()), float(predicted_values.max()))
    ax.plot([0, edge], [0, edge], linestyle="--", color="#d1495b", label="Ideal prediction")
    ax.set(title="Holdout: actual vs predicted rentals", xlabel="Actual rentals", ylabel="Predicted rentals")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    residuals = actual_values - predicted_values
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(predicted_values, residuals, alpha=0.28, s=12, color="#247ba0")
    ax.axhline(0, color="#d1495b", linestyle="--")
    ax.set(title="Holdout residuals", xlabel="Predicted rentals", ylabel="Actual - predicted")
    fig.tight_layout()
    fig.savefig(output / "residuals.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, bins=40, kde=True, ax=ax, color="#247ba0")
    ax.set(title="Holdout residual distribution", xlabel="Actual - predicted rentals")
    fig.tight_layout()
    fig.savefig(output / "residual_distribution.png", dpi=150)
    plt.close(fig)

    ranked = comparison.sort_values("cv_mae", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=ranked, x="cv_mae", y="model", ax=ax, color="#247ba0")
    ax.set(title="Model comparison (training time-series CV)", xlabel="Mean validation MAE (rentals)", ylabel="")
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=150)
    plt.close(fig)


def write_json(path: str | Path, value: dict[str, Any]) -> None:
    """Write report data with non-finite numeric values rejected."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
