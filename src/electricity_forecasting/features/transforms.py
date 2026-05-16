import numpy as np
import pandas as pd


def make_origin_features(
    panel_data: pd.DataFrame,
    lags: list[int],
    rolling_windows: list[int],
    rolling_min_periods: int,
) -> pd.DataFrame:
    """Create calendar, lag, and rolling features at forecast-origin timestamps.

    Args:
        panel_data: Long panel with one row per series/timestamp.
        lags: Lag offsets in native time steps.
        rolling_windows: Rolling window sizes in native time steps.
        rolling_min_periods: Minimum shifted observations required for rolling features.

    Returns:
        DataFrame with origin-time features and original ``y`` as ``y_origin``.
    """
    data = panel_data.sort_values(["unique_id", "ds"]).copy()
    data = data.rename(columns={"ds": "origin_ds", "y": "y_origin"})

    data = add_calendar_features(data, timestamp_column="origin_ds", prefix="origin")
    data = add_cyclical_calendar_features(data, prefix="origin")
    data = add_lag_features(data, lags=lags)
    data = add_rolling_features(
        data,
        rolling_windows=rolling_windows,
        rolling_min_periods=rolling_min_periods,
    )
    return data


def add_calendar_features(
    data: pd.DataFrame,
    timestamp_column: str,
    prefix: str,
) -> pd.DataFrame:
    """Add integer calendar features for a timestamp column.

    Args:
        data: DataFrame containing a timestamp column.
        timestamp_column: Timestamp column name.
        prefix: Prefix for created feature names.

    Returns:
        DataFrame with added calendar features.
    """
    result = data.copy()
    timestamps = pd.to_datetime(result[timestamp_column], errors="raise")
    result[f"{prefix}_hour"] = timestamps.dt.hour.astype("int16")
    result[f"{prefix}_minute"] = timestamps.dt.minute.astype("int16")
    result[f"{prefix}_quarter_hour"] = (timestamps.dt.hour * 4 + timestamps.dt.minute // 15).astype("int16")
    result[f"{prefix}_day_of_week"] = timestamps.dt.dayofweek.astype("int16")
    result[f"{prefix}_day_of_month"] = timestamps.dt.day.astype("int16")
    result[f"{prefix}_day_of_year"] = timestamps.dt.dayofyear.astype("int16")
    result[f"{prefix}_week_of_year"] = timestamps.dt.isocalendar().week.astype("int16")
    result[f"{prefix}_month"] = timestamps.dt.month.astype("int16")
    result[f"{prefix}_is_weekend"] = timestamps.dt.dayofweek.isin([5, 6]).astype("int8")
    return result


def add_cyclical_calendar_features(data: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Add sine/cosine encodings for origin calendar cycles.

    Args:
        data: DataFrame containing integer calendar features.
        prefix: Calendar feature prefix.

    Returns:
        DataFrame with added cyclical features.
    """
    result = data.copy()
    result[f"{prefix}_quarter_hour_sin"] = np.sin(2.0 * np.pi * result[f"{prefix}_quarter_hour"] / 96.0)
    result[f"{prefix}_quarter_hour_cos"] = np.cos(2.0 * np.pi * result[f"{prefix}_quarter_hour"] / 96.0)
    result[f"{prefix}_day_of_week_sin"] = np.sin(2.0 * np.pi * result[f"{prefix}_day_of_week"] / 7.0)
    result[f"{prefix}_day_of_week_cos"] = np.cos(2.0 * np.pi * result[f"{prefix}_day_of_week"] / 7.0)
    result[f"{prefix}_month_sin"] = np.sin(2.0 * np.pi * result[f"{prefix}_month"] / 12.0)
    result[f"{prefix}_month_cos"] = np.cos(2.0 * np.pi * result[f"{prefix}_month"] / 12.0)
    return result


def add_lag_features(data: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    """Add lag features relative to each forecast origin.

    Args:
        data: Origin-feature DataFrame containing ``unique_id`` and ``y_origin``.
        lags: Positive lag offsets in native time steps.

    Returns:
        DataFrame with ``lag_<steps>`` columns.
    """
    result = data.copy()
    grouped = result.groupby("unique_id", observed=True)["y_origin"]
    for lag in lags:
        result[f"lag_{lag}"] = grouped.shift(lag)
    return result


def add_rolling_features(
    data: pd.DataFrame,
    rolling_windows: list[int],
    rolling_min_periods: int,
) -> pd.DataFrame:
    """Add shifted rolling statistics relative to forecast origins.

    Rolling windows are computed from ``y_origin.shift(1)`` per series. This means the
    current origin value is not included in the rolling statistic, and target/future
    observations are never visible.

    Args:
        data: Origin-feature DataFrame containing ``unique_id`` and ``y_origin``.
        rolling_windows: Positive rolling window sizes in native time steps.
        rolling_min_periods: Minimum shifted observations required.

    Returns:
        DataFrame with rolling mean/std/min/max columns.
    """
    result = data.copy()
    shifted_history = result.groupby("unique_id", observed=True)["y_origin"].shift(1)
    for window in rolling_windows:
        min_periods = min(rolling_min_periods, window)
        grouped = shifted_history.groupby(result["unique_id"], observed=True)
        result[f"rolling_mean_{window}"] = grouped.transform(
            lambda series, window=window, min_periods=min_periods: series.rolling(
                window=window,
                min_periods=min_periods,
            ).mean()
        )
        result[f"rolling_std_{window}"] = grouped.transform(
            lambda series, window=window, min_periods=min_periods: series.rolling(
                window=window,
                min_periods=min_periods,
            ).std(ddof=0)
        )
        result[f"rolling_min_{window}"] = grouped.transform(
            lambda series, window=window, min_periods=min_periods: series.rolling(
                window=window,
                min_periods=min_periods,
            ).min()
        )
        result[f"rolling_max_{window}"] = grouped.transform(
            lambda series, window=window, min_periods=min_periods: series.rolling(
                window=window,
                min_periods=min_periods,
            ).max()
        )
    return result
