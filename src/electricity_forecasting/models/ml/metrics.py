import pandas as pd

from electricity_forecasting.metrics import summarize_metrics_by_group


def calculate_ml_metrics(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate ML metrics aggregated by group and by individual series.

    Args:
        predictions: Prediction table with ``y_true`` and ``y_pred``.

    Returns:
        Tuple of ``(metrics_by_group, metrics_by_series)``.
    """
    metrics = summarize_metrics_by_group(
        predictions=predictions,
        group_columns=["series_group", "horizon_steps", "horizon_label", "model"],
    )
    metrics_by_series = summarize_metrics_by_group(
        predictions=predictions,
        group_columns=[
            "series_group",
            "unique_id",
            "horizon_steps",
            "horizon_label",
            "model",
        ],
    )
    return metrics, metrics_by_series


def build_baseline_comparison(
    ml_metrics: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Compare ML metrics against the best baseline by WAPE.

    Args:
        ml_metrics: LightGBM metrics by series group and horizon.
        baseline_metrics: baseline metrics.

    Returns:
        Comparison table with WAPE deltas and improvement flags.
    """
    if baseline_metrics.empty:
        return pd.DataFrame()

    required_columns = {"series_group", "horizon_steps", "horizon_label", "model", "wape", "mae"}
    missing_columns = sorted(required_columns - set(baseline_metrics.columns))
    if missing_columns:
        raise ValueError(f"Baseline metrics are missing columns: {missing_columns}")

    baseline_best = (
        baseline_metrics.sort_values(
            ["series_group", "horizon_steps", "wape", "mae"],
            na_position="last",
        )
        .groupby(["series_group", "horizon_steps"], as_index=False, sort=False)
        .head(1)
        .rename(
            columns={
                "model": "best_baseline_model",
                "mae": "best_baseline_mae",
                "rmse": "best_baseline_rmse",
                "wape": "best_baseline_wape",
                "smape": "best_baseline_smape",
            }
        )
    )
    keep_columns = [
        "series_group",
        "horizon_steps",
        "horizon_label",
        "best_baseline_model",
        "best_baseline_mae",
        "best_baseline_rmse",
        "best_baseline_wape",
        "best_baseline_smape",
    ]
    comparison = ml_metrics.merge(
        baseline_best[keep_columns],
        on=["series_group", "horizon_steps", "horizon_label"],
        how="left",
    )
    comparison = comparison.rename(
        columns={
            "mae": "ml_mae",
            "rmse": "ml_rmse",
            "wape": "ml_wape",
            "smape": "ml_smape",
        }
    )
    comparison["wape_delta_vs_best_baseline"] = comparison["ml_wape"] - comparison["best_baseline_wape"]
    comparison["wape_relative_improvement_pct"] = (
        (comparison["best_baseline_wape"] - comparison["ml_wape"]) / comparison["best_baseline_wape"] * 100.0
    )
    comparison["beats_best_baseline_by_wape"] = comparison["ml_wape"] < comparison["best_baseline_wape"]
    return comparison.sort_values(["series_group", "horizon_steps"]).reset_index(drop=True)


def sample_prediction_rows(predictions: pd.DataFrame, rows_per_group: int) -> pd.DataFrame:
    """Create a compact deterministic CSV prediction sample.

    Args:
        predictions: Full prediction table.
        rows_per_group: Rows to keep per series-group/horizon/model.

    Returns:
        Sampled prediction rows.
    """
    if rows_per_group < 1:
        raise ValueError("rows_per_group must be at least 1")
    return (
        predictions.sort_values(["series_group", "unique_id", "horizon_steps", "target_ds"])
        .groupby(["series_group", "horizon_steps", "model"], group_keys=False)
        .head(rows_per_group)
        .reset_index(drop=True)
    )
