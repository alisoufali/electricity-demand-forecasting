from pathlib import Path

import pandas as pd

DEFAULT_FREQUENCY = pd.Timedelta(minutes=15)
DEFAULT_EVALUATION_DAYS = 90


def parse_optional_timestamp(value: str | None) -> pd.Timestamp | None:
    """Parse an optional timestamp string.

    Args:
        value: Timestamp string or ``None``.

    Returns:
        Parsed timestamp or ``None``.
    """
    if value is None:
        return None
    return pd.Timestamp(value)


def infer_last_complete_timestamp(
    max_timestamp: pd.Timestamp,
    frequency: pd.Timedelta = DEFAULT_FREQUENCY,
) -> pd.Timestamp:
    """Infer the final complete-day timestamp from the observed maximum timestamp.

    The UCI electricity file ends at ``2015-01-01 00:00:00``, which is a partial final
    day if daily aggregations are expected. This helper keeps 15-minute point forecasts
    on complete target days by stepping back to the previous day's final slot.

    Args:
        max_timestamp: Maximum timestamp observed in the data.
        frequency: Native data frequency.

    Returns:
        Last timestamp belonging to a complete day.
    """
    day_start = max_timestamp.normalize()
    expected_day_end = day_start + pd.Timedelta(days=1) - frequency
    if max_timestamp >= expected_day_end:
        return max_timestamp
    return day_start - frequency


def resolve_evaluation_window(
    timestamps: pd.Series,
    evaluation_days: int = DEFAULT_EVALUATION_DAYS,
    evaluation_start: pd.Timestamp | None = None,
    evaluation_end: pd.Timestamp | None = None,
    frequency: pd.Timedelta = DEFAULT_FREQUENCY,
) -> tuple[pd.Timestamp, pd.Timestamp, bool]:
    """Resolve a chronological target-time evaluation window.

    Args:
        timestamps: Series of available timestamps.
        evaluation_days: Number of final complete days to evaluate when start is omitted.
        evaluation_start: Optional explicit evaluation start timestamp.
        evaluation_end: Optional explicit evaluation end timestamp.
        frequency: Native data frequency.

    Returns:
        Tuple of ``(start, end, excluded_partial_final_day)``.

    Raises:
        ValueError: If the resolved window is invalid.
    """
    if evaluation_days < 1:
        raise ValueError("evaluation_days must be at least 1")
    if timestamps.empty:
        raise ValueError("Cannot resolve evaluation window from empty timestamps")

    max_timestamp = pd.to_datetime(timestamps.max())
    inferred_end = infer_last_complete_timestamp(max_timestamp, frequency=frequency)
    excluded_partial_final_day = inferred_end < max_timestamp

    end = evaluation_end if evaluation_end is not None else inferred_end
    start = evaluation_start
    if start is None:
        start = end - pd.Timedelta(days=evaluation_days) + frequency

    if start > end:
        raise ValueError(f"Evaluation start {start} is after evaluation end {end}")

    min_timestamp = pd.to_datetime(timestamps.min())
    if start < min_timestamp:
        raise ValueError(f"Evaluation start {start} is before the first available timestamp {min_timestamp}")
    if end > max_timestamp:
        raise ValueError(f"Evaluation end {end} is after the last available timestamp {max_timestamp}")

    return start, end, excluded_partial_final_day


def ensure_outputs_can_be_written(paths: list[Path], overwrite: bool) -> None:
    """Protect output artifacts unless overwrite is enabled.

    Args:
        paths: Output paths that will be written.
        overwrite: Whether existing outputs may be overwritten.

    Raises:
        FileExistsError: If any output exists and overwrite is false.
    """
    existing_paths = [path for path in paths if path.exists()]
    if existing_paths and not overwrite:
        formatted = "\n".join(f"- {path}" for path in existing_paths)
        raise FileExistsError(f"Output files already exist. Re-run with --overwrite to replace them:\n{formatted}")
