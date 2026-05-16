import pandas as pd

from .utils import (
    _origin_timestamps,
    _series_lookup,
    _target_value,
    format_horizon_label_for_frequency,
)


def make_internal_baseline_predictions(
    panel: pd.DataFrame,
    horizons: list[int],
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    origin_stride_steps: int,
    frequency: pd.Timedelta,
    daily_period_steps: int,
    weekly_period_steps: int,
) -> pd.DataFrame:
    """Create sparse rolling-origin baselines for the classical-model grid.

    Args:
        panel: Selected resampled panel data.
        horizons: Forecast horizons measured in resampled steps.
        evaluation_start: First evaluation origin timestamp.
        evaluation_end: Last target timestamp.
        origin_stride_steps: Number of resampled steps between evaluated origins.
        frequency: Resampled frequency as a Timedelta.
        daily_period_steps: Steps per day after resampling.
        weekly_period_steps: Steps per week after resampling.

    Returns:
        Baseline prediction table.
    """
    rows: list[dict[str, object]] = []
    frequency_minutes = int(frequency / pd.Timedelta(minutes=1))
    for (unique_id, series_group), group_data in panel.groupby(["unique_id", "series_group"], observed=True):
        series = _series_lookup(group_data)
        for origin in _origin_timestamps(series, evaluation_start, evaluation_end, origin_stride_steps):
            origin_value = _target_value(series, origin)
            if origin_value is None:
                continue
            for horizon in horizons:
                target_timestamp = origin + horizon * frequency
                if target_timestamp > evaluation_end:
                    continue
                y_true = _target_value(series, target_timestamp)
                if y_true is None:
                    continue
                lag_1d = _target_value(series, target_timestamp - daily_period_steps * frequency)
                lag_1w = _target_value(series, target_timestamp - weekly_period_steps * frequency)
                predictions = {"last_value": origin_value}
                if lag_1d is not None:
                    predictions["seasonal_naive_1d"] = lag_1d
                if lag_1w is not None:
                    predictions["seasonal_naive_1w"] = lag_1w
                for model_name, y_pred in predictions.items():
                    rows.append(
                        {
                            "unique_id": unique_id,
                            "series_group": series_group,
                            "model": model_name,
                            "origin_ds": origin,
                            "target_ds": target_timestamp,
                            "horizon_steps": horizon,
                            "horizon_label": format_horizon_label_for_frequency(horizon, frequency_minutes),
                            "y_true": y_true,
                            "y_pred": float(y_pred),
                        }
                    )
    return pd.DataFrame(rows)
