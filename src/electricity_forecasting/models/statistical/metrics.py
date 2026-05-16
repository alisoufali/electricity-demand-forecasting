import pandas as pd

from electricity_forecasting.metrics import summarize_metrics_by_group


def calculate_statistical_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate statistical-model metrics by group, model, and horizon.

    Args:
        predictions: Prediction table containing ``y_true`` and ``y_pred``.

    Returns:
        Metrics DataFrame.
    """
    if predictions.empty:
        raise ValueError("Cannot calculate statistical metrics from empty predictions")
    group_columns = ["series_group", "horizon_steps", "horizon_label", "model"]
    return summarize_metrics_by_group(predictions, group_columns=group_columns).sort_values(
        ["series_group", "horizon_steps", "wape", "model"]
    )


def calculate_statistical_metrics_by_series(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate statistical-model metrics by series, model, and horizon.

    Args:
        predictions: Prediction table containing ``y_true`` and ``y_pred``.

    Returns:
        Metrics DataFrame.
    """
    if predictions.empty:
        raise ValueError("Cannot calculate statistical per-series metrics from empty predictions")
    group_columns = ["series_group", "unique_id", "horizon_steps", "horizon_label", "model"]
    return summarize_metrics_by_group(predictions, group_columns=group_columns).sort_values(
        ["series_group", "unique_id", "horizon_steps", "wape", "model"]
    )


def build_internal_baseline_comparison(
    metrics: pd.DataFrame,
    internal_baseline_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Compare statistical models against the best sparse internal baseline.

    Args:
        metrics: Statistical model metrics.
        internal_baseline_metrics: Baseline metrics measured on the same sparse grid.

    Returns:
        Comparison table. Empty when no baseline metrics exist.
    """
    if metrics.empty or internal_baseline_metrics.empty:
        return pd.DataFrame()
    baseline = internal_baseline_metrics.sort_values("wape").drop_duplicates(
        ["series_group", "horizon_steps"], keep="first"
    )
    comparison = metrics.merge(
        baseline[
            [
                "series_group",
                "horizon_steps",
                "model",
                "mae",
                "rmse",
                "wape",
                "smape",
            ]
        ].rename(
            columns={
                "model": "best_sparse_baseline_model",
                "mae": "best_sparse_baseline_mae",
                "rmse": "best_sparse_baseline_rmse",
                "wape": "best_sparse_baseline_wape",
                "smape": "best_sparse_baseline_smape",
            }
        ),
        on=["series_group", "horizon_steps"],
        how="left",
    )
    comparison["wape_delta_vs_sparse_baseline"] = comparison["wape"] - comparison["best_sparse_baseline_wape"]
    comparison["wape_relative_improvement_pct"] = (
        (comparison["best_sparse_baseline_wape"] - comparison["wape"]) / comparison["best_sparse_baseline_wape"] * 100.0
    )
    comparison["beats_sparse_baseline_by_wape"] = comparison["wape_delta_vs_sparse_baseline"] < 0.0
    return comparison.sort_values(["series_group", "horizon_steps", "wape"])


def sample_prediction_rows(
    predictions: pd.DataFrame,
    max_rows: int,
    random_state: int,
) -> pd.DataFrame:
    """Create a deterministic compact prediction sample for CSV export.

    Args:
        predictions: Full prediction table.
        max_rows: Maximum rows to retain.
        random_state: Random seed.

    Returns:
        Sampled prediction table.
    """
    if max_rows < 1 or len(predictions) <= max_rows:
        return predictions.copy()
    return predictions.sample(n=max_rows, random_state=random_state).sort_values(
        ["series_group", "unique_id", "model", "horizon_steps", "target_ds"]
    )
