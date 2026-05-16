from pathlib import Path

import pandas as pd

from electricity_forecasting.models.statistical import (
    load_panel_from_processed,
    resample_panel,
    select_modeling_series,
)

from .constants import MIN_SERIES_ROWS_BUFFER


def load_neural_panel(
    aggregate_path: Path,
    long_selected_path: Path,
    include_aggregate: bool,
    max_client_series: int,
    resample_frequency: str,
    resample_aggregation: str,
    history_days: int | None,
) -> pd.DataFrame:
    """Load, select, resample, and optionally truncate the panel for neural forecasting.

    Args:
        aggregate_path: Processed aggregate Parquet path.
        long_selected_path: Processed selected-client long Parquet path.
        include_aggregate: Whether to include ``aggregate_total``.
        max_client_series: Number of selected clients to retain.
        resample_frequency: Pandas resampling frequency.
        resample_aggregation: Resampling aggregation, either ``mean`` or ``sum``.
        history_days: Optional number of final days retained after resampling.

    Returns:
        Resampled panel with ``unique_id``, ``series_group``, ``ds``, and ``y``.
    """
    initial_client_cap = max_client_series if max_client_series > 0 else None
    panel = load_panel_from_processed(
        aggregate_path=aggregate_path,
        long_selected_path=long_selected_path,
        include_aggregate=include_aggregate,
        max_client_series=initial_client_cap,
    )
    resampled = resample_panel(
        panel=panel,
        frequency=resample_frequency,
        aggregation=resample_aggregation,
    )
    selected = select_modeling_series(
        panel=resampled,
        include_aggregate=include_aggregate,
        max_client_series=max_client_series,
    )
    selected["ds"] = pd.to_datetime(selected["ds"], errors="raise")
    selected["y"] = selected["y"].astype(float)
    if history_days is not None:
        if history_days < 1:
            raise ValueError("history_days must be at least 1 when provided")
        cutoff = selected["ds"].max() - pd.Timedelta(days=history_days)
        selected = selected[selected["ds"].ge(cutoff)].copy()
    if selected.empty:
        raise ValueError("No rows remain after neural panel selection")
    return selected.sort_values(["series_group", "unique_id", "ds"]).reset_index(drop=True)


def filter_series_with_sufficient_history(
    panel: pd.DataFrame,
    horizons: list[int],
    n_windows: int,
    origin_stride_steps: int,
    input_size: int,
    val_size: int,
) -> pd.DataFrame:
    """Drop series that are too short for the requested neural cross-validation grid.

    Args:
        panel: Resampled panel data.
        horizons: Forecast horizons.
        n_windows: Number of cross-validation windows.
        origin_stride_steps: Step size between windows.
        input_size: Model input size.
        val_size: Validation size passed to NeuralForecast.

    Returns:
        Filtered panel.

    Raises:
        ValueError: If every series is removed.
    """
    max_horizon = max(horizons)
    required_rows = input_size + val_size + max_horizon + (n_windows - 1) * origin_stride_steps + MIN_SERIES_ROWS_BUFFER
    series_counts = panel.groupby("unique_id", observed=True).size()
    keep_ids = series_counts[series_counts >= required_rows].index
    filtered = panel[panel["unique_id"].isin(keep_ids)].copy()
    if filtered.empty:
        raise ValueError(
            "No neural series have enough history for the requested configuration. "
            f"Required at least {required_rows} rows per series."
        )
    return filtered.sort_values(["series_group", "unique_id", "ds"]).reset_index(drop=True)
