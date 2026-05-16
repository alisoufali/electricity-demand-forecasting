import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .utils import (
    _origin_timestamps,
    _series_lookup,
    _target_value,
    format_horizon_label_for_frequency,
)


def predict_ets_holdout(
    series_data: pd.DataFrame,
    horizons: list[int],
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    origin_stride_steps: int,
    frequency: pd.Timedelta,
    train_window_days: int,
    seasonal_periods: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Generate ETS forecasts from a single pre-evaluation fit.

    Args:
        series_data: One-series DataFrame with ``unique_id``, ``series_group``, ``ds``, ``y``.
        horizons: Forecast horizons measured in resampled steps.
        evaluation_start: First evaluation origin timestamp.
        evaluation_end: Last target timestamp.
        origin_stride_steps: Number of resampled steps between evaluated origins.
        frequency: Resampled frequency.
        train_window_days: Number of days before evaluation start used for fitting.
        seasonal_periods: Seasonal period in resampled steps.

    Returns:
        Tuple of predictions and training summary metadata.
    """
    unique_id = str(series_data["unique_id"].iloc[0])
    series_group = str(series_data["series_group"].iloc[0])
    series = _series_lookup(series_data)
    train_start = evaluation_start - pd.Timedelta(days=train_window_days)
    train_series = series.loc[(series.index >= train_start) & (series.index < evaluation_start)].dropna()
    if len(train_series) < max(30, seasonal_periods * 2):
        raise ValueError(f"Not enough training observations for ETS series {unique_id}")

    model = ExponentialSmoothing(
        train_series.astype(float),
        trend=None,
        seasonal="add",
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    fitted = model.fit(optimized=True)
    rows: list[dict[str, object]] = []
    frequency_minutes = int(frequency / pd.Timedelta(minutes=1))
    origin_values = _origin_timestamps(series, evaluation_start, evaluation_end, origin_stride_steps)
    forecast_steps = len(series.loc[(series.index >= evaluation_start) & (series.index <= evaluation_end)]) + max(
        horizons
    )
    forecast = fitted.forecast(forecast_steps)

    for origin in origin_values:
        offset = int((origin - evaluation_start) / frequency)
        for horizon in horizons:
            target_timestamp = origin + horizon * frequency
            if target_timestamp > evaluation_end:
                continue
            y_true = _target_value(series, target_timestamp)
            if y_true is None:
                continue
            forecast_position = offset + horizon - 1
            if forecast_position >= len(forecast):
                continue
            rows.append(
                {
                    "unique_id": unique_id,
                    "series_group": series_group,
                    "model": "ets",
                    "origin_ds": origin,
                    "target_ds": target_timestamp,
                    "horizon_steps": horizon,
                    "horizon_label": format_horizon_label_for_frequency(horizon, frequency_minutes),
                    "y_true": y_true,
                    "y_pred": float(forecast.iloc[forecast_position]),
                }
            )

    summary = {
        "unique_id": unique_id,
        "series_group": series_group,
        "model": "ets",
        "train_rows": int(len(train_series)),
        "prediction_rows": int(len(rows)),
        "order": None,
        "seasonal_order": f"seasonal_periods={seasonal_periods}",
        "aic": float(getattr(fitted, "aic", np.nan)),
        "bic": float(getattr(fitted, "bic", np.nan)),
    }
    return pd.DataFrame(rows), summary
