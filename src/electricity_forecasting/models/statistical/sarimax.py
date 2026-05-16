import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .utils import (
    _origin_timestamps,
    _series_lookup,
    _target_value,
    format_horizon_label_for_frequency,
)


def fit_sarimax_result(
    train_series: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> object:
    """Fit a SARIMAX model for one time series.

    Args:
        train_series: Timestamp-indexed training series.
        order: Non-seasonal ARIMA order.
        seasonal_order: Seasonal order.

    Returns:
        Fitted statsmodels result object.
    """
    named_series = train_series.rename("y").astype(float)
    inferred_frequency = pd.infer_freq(named_series.index)
    if inferred_frequency is not None:
        named_series = named_series.asfreq(inferred_frequency)
    model = SARIMAX(
        named_series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def predict_sarimax_rolling(
    series_data: pd.DataFrame,
    horizons: list[int],
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    origin_stride_steps: int,
    frequency: pd.Timedelta,
    train_window_days: int,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Generate SARIMAX rolling-origin forecasts using state updates without refitting.

    Args:
        series_data: One-series DataFrame with ``unique_id``, ``series_group``, ``ds``, ``y``.
        horizons: Forecast horizons measured in resampled steps.
        evaluation_start: First evaluation origin timestamp.
        evaluation_end: Last target timestamp.
        origin_stride_steps: Number of resampled steps between evaluated origins.
        frequency: Resampled frequency.
        train_window_days: Number of days before evaluation start used for fitting.
        order: Non-seasonal ARIMA order.
        seasonal_order: Seasonal order.

    Returns:
        Tuple of predictions and training summary metadata.

    Raises:
        ValueError: If not enough training observations are available.
    """
    unique_id = str(series_data["unique_id"].iloc[0])
    series_group = str(series_data["series_group"].iloc[0])
    series = _series_lookup(series_data)
    train_start = evaluation_start - pd.Timedelta(days=train_window_days)
    train_series = series.loc[(series.index >= train_start) & (series.index < evaluation_start)].dropna()
    if len(train_series) < max(30, seasonal_order[-1] * 2 if seasonal_order[-1] else 30):
        raise ValueError(f"Not enough training observations for SARIMAX series {unique_id}")

    fitted = fit_sarimax_result(train_series, order=order, seasonal_order=seasonal_order)
    result = fitted
    rows: list[dict[str, object]] = []
    frequency_minutes = int(frequency / pd.Timedelta(minutes=1))
    max_horizon = max(horizons)

    origin_set = set(_origin_timestamps(series, evaluation_start, evaluation_end, origin_stride_steps))
    evaluation_values = series.loc[(series.index >= evaluation_start) & (series.index <= evaluation_end)]
    offset = pd.tseries.frequencies.to_offset(frequency)

    for origin_timestamp, origin_value in evaluation_values.items():
        current_origin = pd.Timestamp(origin_timestamp)
        if pd.isna(origin_value):
            continue
        update_index = pd.date_range(start=current_origin, periods=1, freq=offset)
        update_frame = pd.DataFrame({"y": [float(origin_value)]}, index=update_index)
        if current_origin > result.data.dates[-1]:
            result = result.append(update_frame, refit=False)
        if current_origin not in origin_set:
            continue
        forecast = result.forecast(steps=max_horizon)
        for horizon in horizons:
            target_timestamp = current_origin + horizon * frequency
            if target_timestamp > evaluation_end:
                continue
            y_true = _target_value(series, target_timestamp)
            if y_true is None:
                continue
            y_pred = forecast.iloc[horizon - 1]
            rows.append(
                {
                    "unique_id": unique_id,
                    "series_group": series_group,
                    "model": "sarimax",
                    "origin_ds": current_origin,
                    "target_ds": target_timestamp,
                    "horizon_steps": horizon,
                    "horizon_label": format_horizon_label_for_frequency(horizon, frequency_minutes),
                    "y_true": y_true,
                    "y_pred": float(y_pred),
                }
            )

    summary = {
        "unique_id": unique_id,
        "series_group": series_group,
        "model": "sarimax",
        "train_rows": int(len(train_series)),
        "prediction_rows": int(len(rows)),
        "order": str(order),
        "seasonal_order": str(seasonal_order),
        "aic": float(getattr(fitted, "aic", np.nan)),
        "bic": float(getattr(fitted, "bic", np.nan)),
    }
    return pd.DataFrame(rows), summary
