import numpy as np
import pandas as pd

from electricity_forecasting.metrics import summarize_metrics_by_group


def calculate_neural_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate neural metrics by series group, horizon, and model.

    Args:
        predictions: Prediction table.

    Returns:
        Metrics table.
    """
    return summarize_metrics_by_group(
        predictions=predictions,
        group_columns=["series_group", "horizon_steps", "horizon_label", "model"],
    )


def calculate_neural_metrics_by_series(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate neural metrics by individual series, horizon, and model.

    Args:
        predictions: Prediction table.

    Returns:
        Per-series metrics table.
    """
    return summarize_metrics_by_group(
        predictions=predictions,
        group_columns=[
            "series_group",
            "unique_id",
            "horizon_steps",
            "horizon_label",
            "model",
        ],
    )


def build_neural_baseline_comparison(
    neural_metrics: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Compare neural models against the best same-grid baseline by WAPE.

    Args:
        neural_metrics: Neural metrics by group and horizon.
        baseline_metrics: Same-grid baseline metrics.

    Returns:
        Comparison table.
    """
    if neural_metrics.empty or baseline_metrics.empty:
        return pd.DataFrame()

    best_baseline = (
        baseline_metrics.sort_values(
            ["series_group", "horizon_steps", "wape", "mae"],
            na_position="last",
        )
        .groupby(["series_group", "horizon_steps"], as_index=False, sort=False)
        .head(1)
    )
    renamed_baseline = best_baseline.rename(
        columns={
            "model": "best_baseline_model",
            "mae": "best_baseline_mae",
            "rmse": "best_baseline_rmse",
            "wape": "best_baseline_wape",
            "smape": "best_baseline_smape",
        }
    )
    keep_columns = [
        "series_group",
        "horizon_steps",
        "best_baseline_model",
        "best_baseline_mae",
        "best_baseline_rmse",
        "best_baseline_wape",
        "best_baseline_smape",
    ]
    comparison = neural_metrics.merge(
        renamed_baseline[keep_columns],
        on=["series_group", "horizon_steps"],
        how="left",
    )
    comparison = comparison.rename(
        columns={
            "mae": "neural_mae",
            "rmse": "neural_rmse",
            "wape": "neural_wape",
            "smape": "neural_smape",
        }
    )
    comparison["wape_delta_vs_best_baseline"] = comparison["neural_wape"] - comparison["best_baseline_wape"]
    comparison["wape_relative_improvement_pct"] = np.where(
        comparison["best_baseline_wape"].abs() > 1e-8,  # noqa: PLR2004
        -comparison["wape_delta_vs_best_baseline"] / comparison["best_baseline_wape"] * 100.0,
        np.nan,
    )
    comparison["beats_best_baseline_by_wape"] = comparison["wape_delta_vs_best_baseline"] < 0
    return comparison.sort_values(["series_group", "horizon_steps", "neural_wape"])


def sample_prediction_rows(predictions: pd.DataFrame, max_rows_per_group: int) -> pd.DataFrame:
    """Create a deterministic compact prediction sample.

    Args:
        predictions: Full prediction table.
        max_rows_per_group: Maximum rows per series/horizon/model.

    Returns:
        Sampled prediction table.
    """
    if max_rows_per_group < 1:
        raise ValueError("max_rows_per_group must be at least 1")
    return (
        predictions.sort_values(["unique_id", "horizon_steps", "model", "target_ds"])
        .groupby(["unique_id", "horizon_steps", "model"], as_index=False, group_keys=False)
        .head(max_rows_per_group)
        .reset_index(drop=True)
    )
