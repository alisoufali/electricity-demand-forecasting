import pandas as pd

from electricity_forecasting.models.statistical import format_horizon_label_for_frequency

from .constants import NEURAL_CV_IDENTIFIER_COLUMNS


def standardize_neural_predictions(
    raw_predictions: pd.DataFrame,
    horizon_steps: int,
    frequency_minutes: int,
    series_group_map: dict[str, str],
) -> pd.DataFrame:
    """Convert NeuralForecast cross-validation output to the project prediction schema.

    Args:
        raw_predictions: Wide NeuralForecast cross-validation output.
        horizon_steps: Horizon used for the cross-validation run.
        frequency_minutes: Resampled frequency length in minutes.
        series_group_map: Mapping from ``unique_id`` to ``series_group``.

    Returns:
        Long prediction table with ``y_true`` and ``y_pred`` columns.

    Raises:
        ValueError: If required NeuralForecast output columns are missing.
    """
    required_columns = {"unique_id", "ds", "cutoff", "y"}
    missing_columns = sorted(required_columns - set(raw_predictions.columns))
    if missing_columns:
        raise ValueError(f"NeuralForecast output is missing columns: {missing_columns}")

    model_columns = [column for column in raw_predictions.columns if column not in NEURAL_CV_IDENTIFIER_COLUMNS]
    if not model_columns:
        raise ValueError("NeuralForecast output does not contain model prediction columns")

    frames: list[pd.DataFrame] = []
    base = raw_predictions[["unique_id", "cutoff", "ds", "y"]].copy()
    base = base.rename(columns={"cutoff": "origin_ds", "ds": "target_ds", "y": "y_true"})
    base["origin_ds"] = pd.to_datetime(base["origin_ds"], errors="raise")
    base["target_ds"] = pd.to_datetime(base["target_ds"], errors="raise")
    base["horizon_steps"] = int(horizon_steps)
    base["horizon_label"] = format_horizon_label_for_frequency(horizon_steps, frequency_minutes)
    base["series_group"] = base["unique_id"].astype(str).map(series_group_map).fillna("unknown")

    for model_column in model_columns:
        rows = base.copy()
        rows["model"] = _normalize_neural_model_column(model_column)
        rows["y_pred"] = raw_predictions[model_column].astype(float).to_numpy()
        rows = rows.dropna(subset=["y_true", "y_pred"])
        if not rows.empty:
            frames.append(rows)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(
        ["series_group", "unique_id", "horizon_steps", "model", "origin_ds", "target_ds"]
    )


def _normalize_neural_model_column(model_column: str) -> str:
    """Normalize a NeuralForecast prediction column into a stable model name.

    Args:
        model_column: Column name produced by NeuralForecast.

    Returns:
        Lowercase model name.
    """
    return str(model_column).split("-")[0].lower()


def make_same_grid_baseline_predictions(
    panel: pd.DataFrame,
    prediction_grid: pd.DataFrame,
) -> pd.DataFrame:
    """Create leakage-safe naive baselines on the exact neural prediction grid.

    Args:
        panel: Resampled panel with actual observations.
        prediction_grid: Unique neural prediction grid containing origin and target timestamps.

    Returns:
        Baseline prediction table with the same project schema as neural predictions.
    """
    required_columns = {"unique_id", "origin_ds", "target_ds", "y_true", "horizon_steps"}
    missing_columns = sorted(required_columns - set(prediction_grid.columns))
    if missing_columns:
        raise ValueError(f"Prediction grid is missing columns: {missing_columns}")

    lookup_by_series = {
        str(unique_id): group_data.sort_values("ds").set_index("ds")["y"].astype(float)
        for unique_id, group_data in panel.groupby("unique_id", observed=True)
    }
    rows: list[dict[str, object]] = []
    grid = prediction_grid.drop_duplicates(["unique_id", "origin_ds", "target_ds", "horizon_steps"]).copy()
    grid["origin_ds"] = pd.to_datetime(grid["origin_ds"], errors="raise")
    grid["target_ds"] = pd.to_datetime(grid["target_ds"], errors="raise")

    for record in grid.itertuples(index=False):
        unique_id = str(record.unique_id)
        series = lookup_by_series.get(unique_id)
        if series is None:
            continue
        base_values = {
            "last_value": _lookup_timestamp(series, pd.Timestamp(record.origin_ds)),
            "seasonal_naive_1d": _seasonal_lookup(
                series=series,
                origin_ds=pd.Timestamp(record.origin_ds),
                target_ds=pd.Timestamp(record.target_ds),
                period=pd.Timedelta(days=1),
            ),
            "seasonal_naive_1w": _seasonal_lookup(
                series=series,
                origin_ds=pd.Timestamp(record.origin_ds),
                target_ds=pd.Timestamp(record.target_ds),
                period=pd.Timedelta(days=7),
            ),
        }
        for model_name, prediction in base_values.items():
            if prediction is None or pd.isna(prediction):
                continue
            rows.append(
                {
                    "unique_id": unique_id,
                    "series_group": str(record.series_group),
                    "origin_ds": pd.Timestamp(record.origin_ds),
                    "target_ds": pd.Timestamp(record.target_ds),
                    "horizon_steps": int(record.horizon_steps),
                    "horizon_label": str(record.horizon_label),
                    "model": model_name,
                    "y_true": float(record.y_true),
                    "y_pred": float(prediction),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["series_group", "unique_id", "horizon_steps", "model", "origin_ds", "target_ds"]
    )


def _lookup_timestamp(series: pd.Series, timestamp: pd.Timestamp) -> float | None:
    """Return a series value at a timestamp when available.

    Args:
        series: Timestamp-indexed actual values.
        timestamp: Timestamp to look up.

    Returns:
        Float value or ``None`` when unavailable.
    """
    if timestamp not in series.index:
        return None
    value = series.loc[timestamp]
    if pd.isna(value):
        return None
    return float(value)


def _seasonal_lookup(
    series: pd.Series,
    origin_ds: pd.Timestamp,
    target_ds: pd.Timestamp,
    period: pd.Timedelta,
) -> float | None:
    """Return the most recent target-slot-aligned seasonal value available at origin time.

    Args:
        series: Timestamp-indexed actual values.
        origin_ds: Forecast origin timestamp.
        target_ds: Forecast target timestamp.
        period: Seasonal period.

    Returns:
        Seasonal value or ``None`` if unavailable.
    """
    source_timestamp = target_ds - period
    while source_timestamp > origin_ds:
        source_timestamp -= period
    return _lookup_timestamp(series, source_timestamp)
