from pathlib import Path

import pandas as pd

from .constants import DEFAULT_REQUIRED_COLUMNS


def read_prediction_table(path: Path) -> pd.DataFrame:
    """Read a prediction table from CSV or Parquet.

    Args:
        path: Prediction artifact path.

    Returns:
        Prediction DataFrame with parsed timestamp columns.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file extension is unsupported or required columns are missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"Prediction artifact does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        data = pd.read_csv(path)
    elif suffix == ".parquet":
        data = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported prediction file extension: {path.suffix}")

    return normalize_prediction_table(data)


def normalize_prediction_table(data: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a prediction table for anomaly detection.

    Args:
        data: Raw prediction table.

    Returns:
        Normalized prediction table sorted by series, model, horizon, and target timestamp.

    Raises:
        ValueError: If required columns are missing or no rows remain after cleanup.
    """
    missing_columns = sorted(DEFAULT_REQUIRED_COLUMNS - set(data.columns))
    if missing_columns:
        raise ValueError(f"Prediction table is missing columns: {missing_columns}")

    normalized = data.copy()
    normalized["origin_ds"] = pd.to_datetime(normalized["origin_ds"], errors="raise")
    normalized["target_ds"] = pd.to_datetime(normalized["target_ds"], errors="raise")
    normalized["horizon_steps"] = normalized["horizon_steps"].astype(int)
    normalized["unique_id"] = normalized["unique_id"].astype(str)
    normalized["series_group"] = normalized["series_group"].astype(str)
    normalized["model"] = normalized["model"].astype(str)
    normalized["horizon_label"] = normalized["horizon_label"].astype(str)
    normalized["y_true"] = pd.to_numeric(normalized["y_true"], errors="coerce")
    normalized["y_pred"] = pd.to_numeric(normalized["y_pred"], errors="coerce")
    normalized = normalized.dropna(subset=["y_true", "y_pred"])
    if normalized.empty:
        raise ValueError("Prediction table contains no valid y_true/y_pred rows")

    return normalized.sort_values(
        ["series_group", "unique_id", "model", "horizon_steps", "target_ds", "origin_ds"]
    ).reset_index(drop=True)


def parse_optional_int_values(value: str | None) -> list[int] | None:
    """Parse an optional comma-separated integer list.

    Args:
        value: Comma-separated value string or ``None``.

    Returns:
        Parsed integers or ``None``.
    """
    if value is None or not value.strip():
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_optional_string_values(value: str | None) -> list[str] | None:
    """Parse an optional comma-separated string list.

    Args:
        value: Comma-separated value string or ``None``.

    Returns:
        Parsed strings or ``None``.
    """
    if value is None or not value.strip():
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def filter_predictions(
    predictions: pd.DataFrame,
    horizons: list[int] | None = None,
    models: list[str] | None = None,
    series_groups: list[str] | None = None,
    max_client_series: int | None = None,
) -> pd.DataFrame:
    """Filter prediction rows before anomaly detection.

    Args:
        predictions: Normalized prediction table.
        horizons: Optional horizon-step filter.
        models: Optional model-name filter.
        series_groups: Optional series-group filter.
        max_client_series: Optional cap on client series ranked by absolute target volume.

    Returns:
        Filtered prediction table.

    Raises:
        ValueError: If no predictions remain after filtering.
    """
    filtered = predictions.copy()
    if horizons is not None:
        filtered = filtered[filtered["horizon_steps"].isin(horizons)]
    if models is not None:
        filtered = filtered[filtered["model"].isin(models)]
    if series_groups is not None:
        filtered = filtered[filtered["series_group"].isin(series_groups)]

    if max_client_series is not None:
        client_rows = filtered[filtered["series_group"].eq("client")]
        retained_clients = (
            client_rows.groupby("unique_id")["y_true"]
            .apply(lambda values: values.abs().sum())
            .sort_values(ascending=False)
            .head(max_client_series)
            .index
        )
        filtered = filtered[filtered["series_group"].ne("client") | filtered["unique_id"].isin(retained_clients)]

    if filtered.empty:
        raise ValueError("No prediction rows remain after applying anomaly filters")
    return filtered.reset_index(drop=True)
