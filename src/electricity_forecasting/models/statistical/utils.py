from pathlib import Path

import numpy as np
import pandas as pd

from electricity_forecasting.models.baseline import format_horizon_label, prepare_panel_data

from .constants import (
    DEFAULT_HORIZON_LABELS_HOURLY,
    HOURLY_FREQUENCY_MINUTES,
    NATIVE_15_MINUTE_FREQUENCY,
)


def parse_comma_separated_values(value: str, option_name: str) -> list[str]:
    """Parse a comma-separated CLI value into clean strings.

    Args:
        value: Comma-separated values.
        option_name: Human-readable option name used in validation errors.

    Returns:
        Parsed non-empty values.

    Raises:
        ValueError: If no values are provided.
    """
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError(f"At least one value must be provided for {option_name}")
    return values


def parse_int_values(value: str, option_name: str) -> list[int]:
    """Parse a comma-separated CLI value into positive integers.

    Args:
        value: Comma-separated positive integers.
        option_name: Human-readable option name used in validation errors.

    Returns:
        Sorted unique positive integers.

    Raises:
        ValueError: If no positive values are provided.
    """
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values:
        raise ValueError(f"At least one value must be provided for {option_name}")
    invalid_values = [item for item in values if item < 1]
    if invalid_values:
        raise ValueError(f"{option_name} values must be positive integers: {invalid_values}")
    return values


def parse_order(value: str, expected_length: int, option_name: str) -> tuple[int, ...]:
    """Parse an ARIMA/SARIMA order option.

    Args:
        value: Comma-separated integer values.
        expected_length: Required number of integer components.
        option_name: Human-readable option name used in validation errors.

    Returns:
        Parsed order tuple.

    Raises:
        ValueError: If the order is malformed.
    """
    parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if len(parsed) != expected_length:
        raise ValueError(f"{option_name} must contain {expected_length} comma-separated integers; got {parsed}")
    if any(item < 0 for item in parsed):
        raise ValueError(f"{option_name} values must be non-negative: {parsed}")
    return parsed


def format_horizon_label_for_frequency(horizon_steps: int, frequency_minutes: int) -> str:
    """Create a readable horizon label for an arbitrary data frequency.

    Args:
        horizon_steps: Horizon measured in resampled time steps.
        frequency_minutes: Number of minutes in one resampled step.

    Returns:
        Human-readable horizon label.
    """
    if frequency_minutes == HOURLY_FREQUENCY_MINUTES and horizon_steps in DEFAULT_HORIZON_LABELS_HOURLY:
        return DEFAULT_HORIZON_LABELS_HOURLY[horizon_steps]
    if frequency_minutes == NATIVE_15_MINUTE_FREQUENCY:
        return format_horizon_label(horizon_steps)
    minutes = horizon_steps * frequency_minutes
    if minutes % 1440 == 0:
        return f"{minutes // 1440}_days"
    if minutes % 60 == 0:
        return f"{minutes // 60}_hours"
    return f"{minutes}_minutes"


def load_panel_from_processed(
    aggregate_path: Path,
    long_selected_path: Path,
    include_aggregate: bool,
    max_client_series: int | None,
) -> pd.DataFrame:
    """Load aggregate and selected-client data as one panel.

    Args:
        aggregate_path: Processed aggregate Parquet path.
        long_selected_path: Processed selected-client long Parquet path.
        include_aggregate: Whether to include the aggregate total series.
        max_client_series: Optional cap on client series ranked by total load.

    Returns:
        Panel DataFrame with ``unique_id``, ``ds``, ``y``, and ``series_group``.

    Raises:
        FileNotFoundError: If an input artifact does not exist.
        ValueError: If no rows remain.
    """
    if not aggregate_path.exists():
        raise FileNotFoundError(f"Aggregate input does not exist: {aggregate_path}")
    if not long_selected_path.exists():
        raise FileNotFoundError(f"Selected-client input does not exist: {long_selected_path}")

    aggregate_data = pd.read_parquet(aggregate_path)
    long_selected_data = pd.read_parquet(long_selected_path)
    panel = prepare_panel_data(
        aggregate_data=aggregate_data,
        long_selected_data=long_selected_data,
        include_aggregate=include_aggregate,
        max_client_series=max_client_series,
    )
    panel["series_group"] = np.where(panel["unique_id"].eq("aggregate_total"), "aggregate", "client")
    return panel


def resample_panel(
    panel: pd.DataFrame,
    frequency: str,
    aggregation: str,
) -> pd.DataFrame:
    """Resample each panel series to a lower-frequency grid.

    Args:
        panel: DataFrame with ``unique_id``, ``series_group``, ``ds``, and ``y``.
        frequency: Pandas resampling frequency string, for example ``1h``.
        aggregation: Either ``mean`` or ``sum``.

    Returns:
        Resampled panel DataFrame.

    Raises:
        ValueError: If inputs are malformed or resampling removes all rows.
    """
    required_columns = {"unique_id", "series_group", "ds", "y"}
    missing_columns = sorted(required_columns - set(panel.columns))
    if missing_columns:
        raise ValueError(f"Panel data is missing columns: {missing_columns}")
    if aggregation not in {"mean", "sum"}:
        raise ValueError("aggregation must be either 'mean' or 'sum'")

    frames: list[pd.DataFrame] = []
    for (unique_id, series_group), group_data in panel.groupby(["unique_id", "series_group"], observed=True):
        series = group_data[["ds", "y"]].copy()
        series["ds"] = pd.to_datetime(series["ds"], errors="raise")
        series = series.set_index("ds").sort_index()["y"]
        resampled = series.resample(frequency).mean() if aggregation == "mean" else series.resample(frequency).sum()
        resampled = resampled.dropna().reset_index()
        resampled.columns = ["ds", "y"]
        resampled.insert(0, "series_group", str(series_group))
        resampled.insert(0, "unique_id", str(unique_id))
        frames.append(resampled)

    if not frames:
        raise ValueError("No series were available for resampling")
    result = pd.concat(frames, ignore_index=True)
    if result.empty:
        raise ValueError("Resampled panel is empty")
    return result.sort_values(["series_group", "unique_id", "ds"]).reset_index(drop=True)


def select_modeling_series(
    panel: pd.DataFrame,
    include_aggregate: bool,
    max_client_series: int,
) -> pd.DataFrame:
    """Select the aggregate series and a small number of representative clients.

    Args:
        panel: Resampled panel DataFrame.
        include_aggregate: Whether to keep ``aggregate_total``.
        max_client_series: Number of client series to keep.

    Returns:
        Filtered panel DataFrame.

    Raises:
        ValueError: If no rows remain.
    """
    frames: list[pd.DataFrame] = []
    if include_aggregate:
        aggregate = panel[panel["series_group"].eq("aggregate")].copy()
        if not aggregate.empty:
            frames.append(aggregate)

    clients = panel[panel["series_group"].eq("client")].copy()
    if max_client_series > 0 and not clients.empty:
        ranked_clients = (
            clients.groupby("unique_id", observed=True)["y"]
            .sum()
            .sort_values(ascending=False)
            .head(max_client_series)
            .index
        )
        frames.append(clients[clients["unique_id"].isin(ranked_clients)].copy())

    if not frames:
        raise ValueError("No aggregate or client series remain for statistical modeling")
    result = pd.concat(frames, ignore_index=True)
    return result.sort_values(["series_group", "unique_id", "ds"]).reset_index(drop=True)


def resolve_statistical_evaluation_window(
    panel: pd.DataFrame,
    evaluation_days: int,
    evaluation_start: pd.Timestamp | None,
    evaluation_end: pd.Timestamp | None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Resolve an evaluation window shared by all selected statistical series.

    Args:
        panel: Resampled panel DataFrame.
        evaluation_days: Number of final days used when no explicit start is given.
        evaluation_start: Optional explicit evaluation start timestamp.
        evaluation_end: Optional explicit evaluation end timestamp.

    Returns:
        Tuple of evaluation start and end timestamps.

    Raises:
        ValueError: If the window is invalid.
    """
    if evaluation_days < 1:
        raise ValueError("evaluation_days must be at least 1")
    if panel.empty:
        raise ValueError("Cannot resolve evaluation window from an empty panel")

    timestamps = pd.to_datetime(panel["ds"], errors="raise")
    end = pd.Timestamp(evaluation_end) if evaluation_end is not None else timestamps.max()
    start = pd.Timestamp(evaluation_start) if evaluation_start is not None else end - pd.Timedelta(days=evaluation_days)
    if start >= end:
        raise ValueError(f"Evaluation start {start} must be before end {end}")
    if start < timestamps.min():
        raise ValueError(f"Evaluation start {start} is before first timestamp {timestamps.min()}")
    if end > timestamps.max():
        raise ValueError(f"Evaluation end {end} is after last timestamp {timestamps.max()}")
    return start, end


def _series_lookup(series_data: pd.DataFrame) -> pd.Series:
    """Create a timestamp-indexed lookup Series for one time series.

    Args:
        series_data: One-series DataFrame with ``ds`` and ``y``.

    Returns:
        Float Series indexed by timestamp.
    """
    data = series_data[["ds", "y"]].copy()
    data["ds"] = pd.to_datetime(data["ds"], errors="raise")
    return data.sort_values("ds").set_index("ds")["y"].astype(float)


def _origin_timestamps(
    series: pd.Series,
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    origin_stride_steps: int,
) -> list[pd.Timestamp]:
    """Select rolling-origin timestamps on the evaluation interval.

    Args:
        series: Timestamp-indexed actual series.
        evaluation_start: First allowed origin timestamp.
        evaluation_end: Last allowed target timestamp.
        origin_stride_steps: Number of resampled steps between evaluated origins.

    Returns:
        List of timestamp origins.
    """
    if origin_stride_steps < 1:
        raise ValueError("origin_stride_steps must be at least 1")
    candidates = series.loc[(series.index >= evaluation_start) & (series.index <= evaluation_end)].index
    return [pd.Timestamp(item) for index, item in enumerate(candidates) if index % origin_stride_steps == 0]


def _target_value(series: pd.Series, target_timestamp: pd.Timestamp) -> float | None:
    """Return an actual value at a target timestamp if available.

    Args:
        series: Timestamp-indexed actual series.
        target_timestamp: Timestamp to look up.

    Returns:
        Actual value or ``None`` when unavailable.
    """
    if target_timestamp not in series.index:
        return None
    value = series.loc[target_timestamp]
    if pd.isna(value):
        return None
    return float(value)
