from math import sqrt

import numpy as np
import pandas as pd

DEFAULT_PERCENTAGE_EPSILON = 1e-8


def calculate_forecast_metrics(
    data: pd.DataFrame,
    actual_column: str = "y_true",
    predicted_column: str = "y_pred",
    percentage_epsilon: float = DEFAULT_PERCENTAGE_EPSILON,
) -> dict[str, float | int]:
    """Calculate deterministic point-forecast metrics with zero-safe percentages.

    Args:
        data: DataFrame containing actual and predicted values.
        actual_column: Name of the column containing observed values.
        predicted_column: Name of the column containing predicted values.
        percentage_epsilon: Absolute actual-value threshold below which MAPE is skipped.

    Returns:
        Dictionary with observation counts and forecast metrics. Percentage metrics are
        returned as percentages, not fractions.

    Raises:
        ValueError: If the input is empty or required columns are missing.
    """
    required_columns = {actual_column, predicted_column}
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing metric input columns: {missing_columns}")
    if data.empty:
        raise ValueError("Cannot calculate metrics on an empty DataFrame")

    valid_data = data[[actual_column, predicted_column]].dropna()
    if valid_data.empty:
        raise ValueError("Cannot calculate metrics because all rows contain NaN values")

    actual = valid_data[actual_column].astype(float)
    predicted = valid_data[predicted_column].astype(float)
    error = predicted - actual
    absolute_error = error.abs()
    squared_error = error.pow(2)

    actual_abs = actual.abs()
    mape_mask = actual_abs > percentage_epsilon
    smape_denominator = actual_abs + predicted.abs()
    smape_mask = smape_denominator > percentage_epsilon

    actual_abs_sum = actual_abs.sum()
    mape = np.nan
    if mape_mask.any():
        mape = float((absolute_error[mape_mask] / actual_abs[mape_mask]).mean() * 100.0)

    smape = np.nan
    if smape_mask.any():
        smape = float((2.0 * absolute_error[smape_mask] / smape_denominator[smape_mask]).mean() * 100.0)

    wape = np.nan
    if actual_abs_sum > percentage_epsilon:
        wape = float(absolute_error.sum() / actual_abs_sum * 100.0)

    return {
        "n_obs": int(len(valid_data)),
        "zero_actual_count": int((actual_abs <= percentage_epsilon).sum()),
        "mape_valid_count": int(mape_mask.sum()),
        "mae": float(absolute_error.mean()),
        "rmse": float(sqrt(squared_error.mean())),
        "bias": float(error.mean()),
        "mape": mape,
        "smape": smape,
        "wape": wape,
    }


def summarize_metrics_by_group(
    predictions: pd.DataFrame,
    group_columns: list[str],
    percentage_epsilon: float = DEFAULT_PERCENTAGE_EPSILON,
) -> pd.DataFrame:
    """Calculate forecast metrics for each group in a prediction table.

    Args:
        predictions: Prediction DataFrame containing ``y_true`` and ``y_pred``.
        group_columns: Columns used to group predictions before metric calculation.
        percentage_epsilon: Absolute actual-value threshold below which MAPE is skipped.

    Returns:
        DataFrame with one row per group and metric columns.

    Raises:
        ValueError: If a group column is missing.
    """
    missing_columns = sorted(set(group_columns) - set(predictions.columns))
    if missing_columns:
        raise ValueError(f"Missing metric group columns: {missing_columns}")

    rows: list[dict[str, object]] = []
    for group_key, group_data in predictions.groupby(group_columns, dropna=False):
        group_values = [group_key] if len(group_columns) == 1 else list(group_key)
        row = dict(zip(group_columns, group_values, strict=True))
        row.update(
            calculate_forecast_metrics(
                group_data,
                percentage_epsilon=percentage_epsilon,
            )
        )
        rows.append(row)

    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)
