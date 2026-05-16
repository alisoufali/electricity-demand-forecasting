from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import numpy as np
import pandas as pd

from .constants import MIN_PROPHET_HISTORY_ROWS
from .utils import (
    _origin_timestamps,
    _series_lookup,
    _target_value,
    format_horizon_label_for_frequency,
)


def _import_prophet_class() -> object:
    """Import Prophet only when the Prophet model is explicitly requested.

    Returns:
        Prophet class.

    Raises:
        ImportError: If Prophet is not installed.
    """
    try:
        from prophet import Prophet  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("Prophet was requested but is not installed. Install it with: uv add prophet") from exc
    return Prophet


def predict_prophet_rolling_refit(
    series_data: pd.DataFrame,
    horizons: list[int],
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    origin_stride_steps: int,
    frequency: pd.Timedelta,
    train_window_days: int,
    daily_seasonality: bool,
    weekly_seasonality: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Generate Prophet forecasts with sparse rolling-origin refits.

    Args:
        series_data: One-series DataFrame with ``unique_id``, ``series_group``, ``ds``, ``y``.
        horizons: Forecast horizons measured in resampled steps.
        evaluation_start: First evaluation origin timestamp.
        evaluation_end: Last target timestamp.
        origin_stride_steps: Number of resampled steps between evaluated origins.
        frequency: Resampled frequency.
        train_window_days: Number of days retained before each origin.
        daily_seasonality: Whether Prophet should use daily seasonality.
        weekly_seasonality: Whether Prophet should use weekly seasonality.

    Returns:
        Tuple of predictions and training summary metadata.
    """
    prophet_class = _import_prophet_class()
    unique_id = str(series_data["unique_id"].iloc[0])
    series_group = str(series_data["series_group"].iloc[0])
    series = _series_lookup(series_data)
    rows: list[dict[str, object]] = []
    fit_count = 0
    train_row_counts: list[int] = []
    frequency_minutes = int(frequency / pd.Timedelta(minutes=1))

    for origin in _origin_timestamps(series, evaluation_start, evaluation_end, origin_stride_steps):
        history_start = origin - pd.Timedelta(days=train_window_days)
        history = series.loc[(series.index >= history_start) & (series.index <= origin)].dropna()
        if len(history) < MIN_PROPHET_HISTORY_ROWS:
            continue
        target_rows: list[dict[str, object]] = []
        for horizon in horizons:
            target_timestamp = origin + horizon * frequency
            if target_timestamp > evaluation_end:
                continue
            y_true = _target_value(series, target_timestamp)
            if y_true is None:
                continue
            target_rows.append(
                {
                    "target_ds": target_timestamp,
                    "horizon_steps": horizon,
                    "horizon_label": format_horizon_label_for_frequency(horizon, frequency_minutes),
                    "y_true": y_true,
                }
            )
        if not target_rows:
            continue

        train_frame = history.reset_index()
        train_frame.columns = ["ds", "y"]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            model = prophet_class(
                daily_seasonality=daily_seasonality,
                weekly_seasonality=weekly_seasonality,
                yearly_seasonality=False,
            )
            model.fit(train_frame)
            future = pd.DataFrame({"ds": [row["target_ds"] for row in target_rows]})
            forecast = model.predict(future)
        predictions = dict(zip(forecast["ds"], forecast["yhat"], strict=False))
        fit_count += 1
        train_row_counts.append(int(len(train_frame)))
        for row in target_rows:
            rows.append(
                {
                    "unique_id": unique_id,
                    "series_group": series_group,
                    "model": "prophet",
                    "origin_ds": origin,
                    "target_ds": row["target_ds"],
                    "horizon_steps": row["horizon_steps"],
                    "horizon_label": row["horizon_label"],
                    "y_true": row["y_true"],
                    "y_pred": float(predictions[row["target_ds"]]),
                }
            )

    summary = {
        "unique_id": unique_id,
        "series_group": series_group,
        "model": "prophet",
        "train_rows": int(np.mean(train_row_counts)) if train_row_counts else 0,
        "prediction_rows": int(len(rows)),
        "order": None,
        "seasonal_order": f"daily={daily_seasonality}, weekly={weekly_seasonality}",
        "aic": np.nan,
        "bic": np.nan,
        "refit_count": fit_count,
    }
    return pd.DataFrame(rows), summary
