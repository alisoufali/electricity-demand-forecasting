import numpy as np
import pandas as pd

from .constants import DEFAULT_PERCENTAGE_EPSILON
from .schema import build_empty_anomaly_table, select_anomaly_columns


def add_residual_columns(
    predictions: pd.DataFrame,
    percentage_epsilon: float = DEFAULT_PERCENTAGE_EPSILON,
) -> pd.DataFrame:
    """Add residual, absolute-error, and percentage-error columns.

    Args:
        predictions: Forecast prediction table.
        percentage_epsilon: Minimum absolute actual value used for percentage errors.

    Returns:
        Prediction table with residual feature columns.
    """
    data = predictions.copy()
    data["residual"] = data["y_true"] - data["y_pred"]
    data["abs_error"] = data["residual"].abs()
    actual_abs = data["y_true"].abs()
    data["absolute_percentage_error"] = np.where(
        actual_abs > percentage_epsilon,
        data["abs_error"] / actual_abs * 100.0,
        np.nan,
    )
    return data


def calculate_robust_zscore(
    values: pd.Series,
    epsilon: float = DEFAULT_PERCENTAGE_EPSILON,
) -> pd.Series:
    """Calculate median/MAD robust z-scores.

    Args:
        values: Numeric values.
        epsilon: Minimum allowed scaled MAD denominator.

    Returns:
        Robust z-score Series aligned to ``values``.
    """
    numeric = values.astype(float)
    median = numeric.median()
    mad = (numeric - median).abs().median()
    scaled_mad = 1.4826 * mad
    if not np.isfinite(scaled_mad) or scaled_mad <= epsilon:
        std = numeric.std(ddof=0)
        denominator = std if np.isfinite(std) and std > epsilon else np.nan
    else:
        denominator = scaled_mad
    if not np.isfinite(denominator):
        return pd.Series(np.nan, index=values.index)
    return (numeric - median) / denominator


def build_residual_anomalies(
    predictions: pd.DataFrame,
    residual_z_threshold: float,
    percentage_error_threshold: float,
    percentage_epsilon: float = DEFAULT_PERCENTAGE_EPSILON,
) -> pd.DataFrame:
    """Detect anomalies from forecast residuals.

    Args:
        predictions: Forecast predictions with actual and predicted values.
        residual_z_threshold: Absolute robust residual z-score threshold.
        percentage_error_threshold: Absolute percentage error threshold in percent.
        percentage_epsilon: Minimum absolute actual value used for percentage errors.

    Returns:
        Residual anomaly rows.
    """
    scored = add_residual_columns(predictions, percentage_epsilon=percentage_epsilon)
    group_columns = ["series_group", "unique_id", "model", "horizon_steps"]
    scored["residual_robust_z"] = scored.groupby(group_columns, group_keys=False)["residual"].apply(
        calculate_robust_zscore
    )
    scored["residual_robust_z_abs"] = scored["residual_robust_z"].abs()
    z_score_flag = scored["residual_robust_z_abs"] >= residual_z_threshold
    percentage_flag = scored["absolute_percentage_error"] >= percentage_error_threshold
    anomalies = scored[z_score_flag | percentage_flag].copy()
    if anomalies.empty:
        return build_empty_anomaly_table()

    anomalies["anomaly_method"] = "forecast_residual"
    anomalies["rolling_z"] = np.nan
    anomalies["rolling_mean"] = np.nan
    anomalies["rolling_std"] = np.nan
    anomalies["daily_value"] = np.nan
    anomalies["daily_expected"] = np.nan
    anomalies["daily_robust_z"] = np.nan
    anomalies["anomaly_score"] = np.nanmax(
        np.column_stack(
            [
                anomalies["residual_robust_z_abs"].to_numpy(dtype=float),
                (anomalies["absolute_percentage_error"] / percentage_error_threshold).to_numpy(dtype=float),
            ]
        ),
        axis=1,
    )
    anomalies["anomaly_reason"] = np.select(
        [
            z_score_flag.loc[anomalies.index] & percentage_flag.loc[anomalies.index],
            z_score_flag.loc[anomalies.index],
        ],
        ["large residual z-score and percentage error", "large residual z-score"],
        default="large percentage error",
    )
    return select_anomaly_columns(anomalies)


def choose_single_prediction_per_timestamp(
    predictions: pd.DataFrame,
    preferred_horizon_steps: int | None = None,
    preferred_model: str | None = None,
) -> pd.DataFrame:
    """Select one actual-value row per series/timestamp from a prediction table.

    Args:
        predictions: Forecast prediction table.
        preferred_horizon_steps: Optional horizon to prioritize.
        preferred_model: Optional model to prioritize.

    Returns:
        Actual-value table with one row per unique_id and target timestamp.

    Raises:
        ValueError: If no rows remain after applying preferences.
    """
    selected = predictions.copy()
    if preferred_horizon_steps is not None:
        selected = selected[selected["horizon_steps"].eq(preferred_horizon_steps)]
    if preferred_model is not None:
        selected = selected[selected["model"].eq(preferred_model)]
    if selected.empty:
        raise ValueError("No predictions remain for actual-value anomaly scoring")
    return (
        selected.sort_values(["unique_id", "target_ds", "horizon_steps", "model"])
        .drop_duplicates(["series_group", "unique_id", "target_ds"])
        .reset_index(drop=True)
    )


def build_rolling_observed_anomalies(
    predictions: pd.DataFrame,
    rolling_window_steps: int,
    min_periods: int,
    rolling_z_threshold: float,
    preferred_horizon_steps: int | None = None,
    preferred_model: str | None = None,
) -> pd.DataFrame:
    """Detect observed-value anomalies with trailing rolling z-scores.

    Args:
        predictions: Forecast prediction table used as actual-value source.
        rolling_window_steps: Trailing rolling window size in rows per series.
        min_periods: Minimum shifted observations required for rolling statistics.
        rolling_z_threshold: Absolute rolling z-score threshold.
        preferred_horizon_steps: Optional horizon used to deduplicate actual values.
        preferred_model: Optional model used to deduplicate actual values.

    Returns:
        Rolling observed-value anomaly rows.
    """
    actuals = choose_single_prediction_per_timestamp(
        predictions,
        preferred_horizon_steps=preferred_horizon_steps,
        preferred_model=preferred_model,
    )
    actuals = actuals.sort_values(["series_group", "unique_id", "target_ds"]).copy()

    rows: list[pd.DataFrame] = []
    for _, group_data in actuals.groupby(["series_group", "unique_id"], observed=True):
        group = group_data.copy().sort_values("target_ds")
        shifted = group["y_true"].shift(1)
        group["rolling_mean"] = shifted.rolling(rolling_window_steps, min_periods=min_periods).mean()
        group["rolling_std"] = shifted.rolling(rolling_window_steps, min_periods=min_periods).std(ddof=0)
        valid_std = group["rolling_std"].replace(0.0, np.nan)
        group["rolling_z"] = (group["y_true"] - group["rolling_mean"]) / valid_std
        rows.append(group)

    scored = pd.concat(rows, ignore_index=True) if rows else actuals.iloc[0:0].copy()
    anomalies = scored[scored["rolling_z"].abs() >= rolling_z_threshold].copy()
    if anomalies.empty:
        return build_empty_anomaly_table()

    anomalies = add_residual_columns(anomalies)
    anomalies["residual_robust_z"] = np.nan
    anomalies["residual_robust_z_abs"] = np.nan
    anomalies["daily_value"] = np.nan
    anomalies["daily_expected"] = np.nan
    anomalies["daily_robust_z"] = np.nan
    anomalies["anomaly_method"] = "rolling_observed_zscore"
    anomalies["anomaly_score"] = anomalies["rolling_z"].abs()
    anomalies["anomaly_reason"] = "observed value outside trailing rolling band"
    return select_anomaly_columns(anomalies)


def build_pattern_break_anomalies(
    predictions: pd.DataFrame,
    daily_z_threshold: float,
    trailing_days: int,
    min_periods: int,
    preferred_horizon_steps: int | None = None,
    preferred_model: str | None = None,
) -> pd.DataFrame:
    """Detect daily pattern breaks from trailing daily totals.

    Args:
        predictions: Forecast prediction table used as actual-value source.
        daily_z_threshold: Absolute robust z-score threshold for daily totals.
        trailing_days: Trailing day window used as daily expectation.
        min_periods: Minimum previous days required before scoring.
        preferred_horizon_steps: Optional horizon used to deduplicate actual values.
        preferred_model: Optional model used to deduplicate actual values.

    Returns:
        Daily pattern-break anomaly rows.
    """
    actuals = choose_single_prediction_per_timestamp(
        predictions,
        preferred_horizon_steps=preferred_horizon_steps,
        preferred_model=preferred_model,
    )
    actuals = actuals.sort_values(["series_group", "unique_id", "target_ds"]).copy()
    actuals["date"] = actuals["target_ds"].dt.normalize()

    daily = (
        actuals.groupby(["series_group", "unique_id", "date"], as_index=False)
        .agg(daily_value=("y_true", "sum"), daily_points=("y_true", "size"))
        .sort_values(["series_group", "unique_id", "date"])
    )
    rows: list[pd.DataFrame] = []
    for _, group_data in daily.groupby(["series_group", "unique_id"], observed=True):
        group = group_data.copy().sort_values("date")
        shifted = group["daily_value"].shift(1)
        group["daily_expected"] = shifted.rolling(trailing_days, min_periods=min_periods).median()
        group["daily_abs_deviation"] = (shifted - group["daily_expected"]).abs()
        group["daily_mad"] = (
            group["daily_abs_deviation"]
            .rolling(
                trailing_days,
                min_periods=min_periods,
            )
            .median()
        )
        denominator = (1.4826 * group["daily_mad"]).replace(0.0, np.nan)
        group["daily_robust_z"] = (group["daily_value"] - group["daily_expected"]) / denominator
        rows.append(group)

    scored = pd.concat(rows, ignore_index=True) if rows else daily.iloc[0:0].copy()
    anomalies = scored[scored["daily_robust_z"].abs() >= daily_z_threshold].copy()
    if anomalies.empty:
        return build_empty_anomaly_table()

    anomalies["target_ds"] = anomalies["date"]
    anomalies["origin_ds"] = pd.NaT
    anomalies["horizon_steps"] = 0
    anomalies["horizon_label"] = "daily"
    anomalies["model"] = "observed_daily_total"
    anomalies["y_true"] = anomalies["daily_value"]
    anomalies["y_pred"] = anomalies["daily_expected"]
    anomalies = add_residual_columns(anomalies)
    anomalies["residual_robust_z"] = np.nan
    anomalies["residual_robust_z_abs"] = np.nan
    anomalies["rolling_z"] = np.nan
    anomalies["rolling_mean"] = np.nan
    anomalies["rolling_std"] = np.nan
    anomalies["anomaly_method"] = "daily_pattern_break"
    anomalies["anomaly_score"] = anomalies["daily_robust_z"].abs()
    anomalies["anomaly_reason"] = "daily total outside trailing robust daily pattern"
    return select_anomaly_columns(anomalies)
