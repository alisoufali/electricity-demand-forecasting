import numpy as np
import pandas as pd

from electricity_forecasting.models.baseline import format_horizon_label

from .constants import DEFAULT_FREQUENCY_MINUTES, IDENTIFIER_COLUMNS
from .transforms import (
    add_calendar_features,
    add_cyclical_calendar_features,
    make_origin_features,
)


def prepare_feature_panel(
    aggregate_data: pd.DataFrame,
    long_selected_data: pd.DataFrame,
    include_aggregate: bool = True,
    max_client_series: int | None = None,
) -> pd.DataFrame:
    """Combine aggregate and selected-client series into one long feature panel.

    Args:
        aggregate_data: Aggregate time series with ``ds`` and ``y`` columns.
        long_selected_data: Selected-client long data with ``unique_id``, ``ds``, and ``y``.
        include_aggregate: Whether to add aggregate_total as a series.
        max_client_series: Optional cap on selected clients ranked by total load.

    Returns:
        Long panel with ``unique_id``, ``ds``, ``y``, and ``series_group`` columns.

    Raises:
        ValueError: If required columns are missing or no series remain.
    """
    _validate_required_columns(aggregate_data, ["ds", "y"], "aggregate_data")
    _validate_required_columns(long_selected_data, ["unique_id", "ds", "y"], "long_selected_data")

    frames: list[pd.DataFrame] = []
    if include_aggregate:
        aggregate_frame = aggregate_data[["ds", "y"]].copy()
        aggregate_frame["unique_id"] = "aggregate_total"
        aggregate_frame["series_group"] = "aggregate"
        frames.append(aggregate_frame[["unique_id", "ds", "y", "series_group"]])

    client_frame = long_selected_data[["unique_id", "ds", "y"]].copy()
    if max_client_series is not None:
        ranked_clients = (
            client_frame.groupby("unique_id", observed=True)["y"]
            .sum()
            .sort_values(ascending=False)
            .head(max_client_series)
            .index.tolist()
        )
        client_frame = client_frame[client_frame["unique_id"].isin(ranked_clients)].copy()
    if not client_frame.empty:
        client_frame["series_group"] = "client"
        frames.append(client_frame[["unique_id", "ds", "y", "series_group"]])

    if not frames:
        raise ValueError("No series were selected for feature generation")

    panel = pd.concat(frames, ignore_index=True)
    panel["ds"] = pd.to_datetime(panel["ds"], errors="raise")
    panel["y"] = panel["y"].astype(float)
    panel = panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    _validate_series_grid(panel)
    return panel


def build_feature_matrix(
    panel_data: pd.DataFrame,
    horizons: list[int],
    lags: list[int],
    rolling_windows: list[int],
    rolling_min_periods: int,
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    frequency_minutes: int = DEFAULT_FREQUENCY_MINUTES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build leakage-safe supervised feature rows for multiple forecast horizons.

    Features are computed at the forecast origin timestamp. Targets are shifted forward
    by each horizon. Rolling features are based on shifted history, so they never include
    the target timestamp or any future observations.

    Args:
        panel_data: Long panel with ``unique_id``, ``ds``, ``y``, and ``series_group``.
        horizons: Forecast horizons in native 15-minute steps.
        lags: Lag offsets in native 15-minute steps.
        rolling_windows: Trailing rolling window sizes in native 15-minute steps.
        rolling_min_periods: Minimum periods required for rolling features.
        evaluation_start: First target timestamp assigned to evaluation split.
        evaluation_end: Last retained target timestamp assigned to evaluation split.
        frequency_minutes: Native time-step size in minutes.

    Returns:
        Tuple of ``(feature_matrix, feature_summary)``.

    Raises:
        ValueError: If the configuration is invalid or no rows survive feature creation.
    """
    _validate_required_columns(
        panel_data,
        ["unique_id", "ds", "y", "series_group"],
        "panel_data",
    )
    if rolling_min_periods < 1:
        raise ValueError("rolling_min_periods must be at least 1")
    if evaluation_start > evaluation_end:
        raise ValueError("evaluation_start must be before or equal to evaluation_end")

    origin_features = make_origin_features(
        panel_data=panel_data,
        lags=lags,
        rolling_windows=rolling_windows,
        rolling_min_periods=rolling_min_periods,
    )

    horizon_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []
    feature_columns = get_feature_columns(origin_features)

    for horizon in horizons:
        horizon_frame = make_horizon_frame(
            origin_features=origin_features,
            horizon_steps=horizon,
            feature_columns=feature_columns,
            evaluation_start=evaluation_start,
            evaluation_end=evaluation_end,
            frequency_minutes=frequency_minutes,
        )
        horizon_frames.append(horizon_frame)
        summary_rows.extend(
            summarize_feature_rows(
                horizon_frame=horizon_frame,
                horizon_steps=horizon,
                feature_columns=feature_columns,
                original_origin_rows=len(origin_features),
            )
        )

    feature_matrix = pd.concat(horizon_frames, ignore_index=True)
    feature_matrix = feature_matrix.sort_values(["unique_id", "horizon_steps", "origin_ds"]).reset_index(drop=True)

    if feature_matrix.empty:
        raise ValueError("Feature matrix is empty after lag/rolling/target filtering")

    summary = pd.DataFrame(summary_rows).sort_values(
        ["horizon_steps", "series_group", "unique_id"],
        na_position="first",
    )
    return feature_matrix, summary.reset_index(drop=True)


def make_horizon_frame(
    origin_features: pd.DataFrame,
    horizon_steps: int,
    feature_columns: list[str],
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    frequency_minutes: int,
) -> pd.DataFrame:
    """Create supervised rows for one forecast horizon.

    Args:
        origin_features: Origin feature table with one row per series/timestamp.
        horizon_steps: Forecast horizon in native time steps.
        feature_columns: Feature columns that must be complete.
        evaluation_start: First target timestamp assigned to evaluation split.
        evaluation_end: Last retained target timestamp assigned to evaluation split.
        frequency_minutes: Native interval length in minutes.

    Returns:
        Horizon-specific supervised feature table.
    """
    frame = origin_features.copy()
    grouped = frame.groupby("unique_id", observed=True)
    frame["y"] = grouped["y_origin"].shift(-horizon_steps)
    frame["target_ds"] = grouped["origin_ds"].shift(-horizon_steps)
    expected_target_ds = frame["origin_ds"] + pd.to_timedelta(
        horizon_steps * frequency_minutes,
        unit="m",
    )
    frame["target_grid_matches"] = frame["target_ds"].eq(expected_target_ds)
    frame["horizon_steps"] = horizon_steps
    frame["horizon_label"] = format_horizon_label(horizon_steps)
    frame = frame[frame["target_ds"].notna()]
    frame = frame[frame["target_ds"] <= evaluation_end]
    frame = frame[frame["target_grid_matches"]]
    frame = add_calendar_features(frame, timestamp_column="target_ds", prefix="target")
    frame = add_cyclical_calendar_features(frame, prefix="target")
    frame["split"] = np.where(
        frame["target_ds"] >= evaluation_start,
        "evaluation",
        "train",
    )

    retained_columns = [
        *IDENTIFIER_COLUMNS,
        "y",
        "target_grid_matches",
        *feature_columns,
        *get_target_calendar_columns(frame),
    ]
    frame = frame[retained_columns]
    required_complete_columns = ["y", *feature_columns]
    frame = frame.dropna(subset=required_complete_columns).reset_index(drop=True)
    return frame


def summarize_feature_rows(
    horizon_frame: pd.DataFrame,
    horizon_steps: int,
    feature_columns: list[str],
    original_origin_rows: int,
) -> list[dict[str, object]]:
    """Summarize row retention for one horizon.

    Args:
        horizon_frame: Built feature rows for one horizon.
        horizon_steps: Forecast horizon in native time steps.
        feature_columns: Feature columns in the matrix.
        original_origin_rows: Number of origin rows before filtering.

    Returns:
        Summary rows for all data, aggregate, clients, and each individual series.
    """
    rows: list[dict[str, object]] = []
    groups: list[tuple[str, pd.DataFrame]] = [("all", horizon_frame)]
    for series_group, group_data in horizon_frame.groupby("series_group", observed=True):
        groups.append((str(series_group), group_data))
    for label, group_data in groups:
        rows.append(
            _make_summary_row(
                label=label,
                unique_id=None,
                data=group_data,
                horizon_steps=horizon_steps,
                feature_columns=feature_columns,
                original_origin_rows=original_origin_rows,
            )
        )
    for (series_group, unique_id), group_data in horizon_frame.groupby(
        ["series_group", "unique_id"],
        observed=True,
    ):
        rows.append(
            _make_summary_row(
                label=str(series_group),
                unique_id=str(unique_id),
                data=group_data,
                horizon_steps=horizon_steps,
                feature_columns=feature_columns,
                original_origin_rows=original_origin_rows,
            )
        )
    return rows


def sample_feature_validation_rows(
    feature_matrix: pd.DataFrame,
    rows_per_horizon: int,
) -> pd.DataFrame:
    """Create a deterministic sample for manual leakage checks.

    Args:
        feature_matrix: Generated supervised feature matrix.
        rows_per_horizon: Number of rows to sample for each horizon.

    Returns:
        Compact DataFrame with key columns for manual validation.
    """
    preferred_columns = [
        "unique_id",
        "series_group",
        "horizon_steps",
        "horizon_label",
        "split",
        "origin_ds",
        "target_ds",
        "y_origin",
        "y",
        "lag_1",
        "lag_4",
        "lag_96",
        "lag_672",
        "rolling_mean_96",
        "rolling_mean_672",
    ]
    available_columns = [column for column in preferred_columns if column in feature_matrix.columns]
    samples: list[pd.DataFrame] = []
    for _, group_data in feature_matrix.groupby("horizon_steps", observed=True):
        samples.append(group_data.head(rows_per_horizon)[available_columns])
    if not samples:
        return pd.DataFrame(columns=available_columns)
    return pd.concat(samples, ignore_index=True)


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    """Return model feature columns from an origin-feature DataFrame.

    Args:
        data: Origin-feature DataFrame.

    Returns:
        Ordered feature column names available at forecast origin.
    """
    excluded_columns = {"unique_id", "series_group", "origin_ds", "target_ds", "y", "split"}
    candidate_columns = [column for column in data.columns if column not in excluded_columns]
    return [column for column in candidate_columns if pd.api.types.is_numeric_dtype(data[column])]


def get_target_calendar_columns(data: pd.DataFrame) -> list[str]:
    """Return target timestamp calendar feature columns.

    Args:
        data: Horizon-specific DataFrame.

    Returns:
        Ordered target calendar feature columns.
    """
    return [
        column
        for column in data.columns
        if column.startswith("target_") and column not in {"target_ds", "target_grid_matches"}
    ]


def _validate_required_columns(data: pd.DataFrame, columns: list[str], name: str) -> None:
    missing_columns = sorted(set(columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"{name} is missing required columns: {missing_columns}")


def _validate_series_grid(panel: pd.DataFrame) -> None:
    duplicate_count = int(panel.duplicated(["unique_id", "ds"]).sum())
    if duplicate_count:
        raise ValueError(f"Panel contains duplicate series/timestamp rows: {duplicate_count}")
    if panel["y"].isna().any():
        raise ValueError("Panel contains missing target values")
    if panel["y"].lt(0).any():
        raise ValueError("Panel contains negative target values")


def _make_summary_row(
    label: str,
    unique_id: str | None,
    data: pd.DataFrame,
    horizon_steps: int,
    feature_columns: list[str],
    original_origin_rows: int,
) -> dict[str, object]:
    feature_null_count = int(data[feature_columns].isna().sum().sum()) if not data.empty else 0
    return {
        "series_group": label,
        "unique_id": unique_id,
        "horizon_steps": horizon_steps,
        "horizon_label": format_horizon_label(horizon_steps),
        "rows": int(len(data)),
        "train_rows": int((data["split"] == "train").sum()) if not data.empty else 0,
        "evaluation_rows": int((data["split"] == "evaluation").sum()) if not data.empty else 0,
        "series_count": int(data["unique_id"].nunique()) if not data.empty else 0,
        "original_origin_rows": int(original_origin_rows),
        "feature_columns": int(len(feature_columns)),
        "feature_null_count_after_filtering": feature_null_count,
        "target_min": float(data["y"].min()) if not data.empty else np.nan,
        "target_max": float(data["y"].max()) if not data.empty else np.nan,
        "target_mean": float(data["y"].mean()) if not data.empty else np.nan,
    }
