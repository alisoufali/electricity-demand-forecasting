import numpy as np
import pandas as pd

HORIZON_LABELS = {
    4: "1_hour",
    96: "24_hours",
    672: "7_days",
}

BASELINE_MODEL_DESCRIPTIONS = {
    "last_value": "Repeat the value observed at the forecast origin.",
    "seasonal_naive_1d": (
        "Repeat the most recent observed value aligned to the target 15-minute slot with a 1-day seasonal period."
    ),
    "seasonal_naive_1w": (
        "Repeat the most recent observed value aligned to the target 15-minute slot with a 1-week seasonal period."
    ),
    "rolling_mean_1d": "Use the trailing 96-step mean available at the forecast origin.",
    "rolling_mean_1w": "Use the trailing 672-step mean available at the forecast origin.",
}


def parse_horizons(value: str) -> list[int]:
    """Parse a comma-separated horizon string into positive integer steps.

    Args:
        value: Comma-separated horizon steps, for example ``"4,96,672"``.

    Returns:
        Sorted unique horizon steps.

    Raises:
        ValueError: If no valid positive horizons are provided.
    """
    horizons = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not horizons:
        raise ValueError("At least one horizon must be provided")
    invalid_horizons = [horizon for horizon in horizons if horizon < 1]
    if invalid_horizons:
        raise ValueError(f"Horizons must be positive integers: {invalid_horizons}")
    return horizons


def format_horizon_label(horizon_steps: int) -> str:
    """Create a readable label for a horizon measured in 15-minute steps.

    Args:
        horizon_steps: Forecast horizon in 15-minute steps.

    Returns:
        Readable horizon label.
    """
    if horizon_steps in HORIZON_LABELS:
        return HORIZON_LABELS[horizon_steps]
    minutes = horizon_steps * 15
    if minutes % 1440 == 0:
        return f"{minutes // 1440}_days"
    if minutes % 60 == 0:
        return f"{minutes // 60}_hours"
    return f"{minutes}_minutes"


def prepare_panel_data(
    aggregate_data: pd.DataFrame,
    long_selected_data: pd.DataFrame,
    include_aggregate: bool = True,
    max_client_series: int | None = None,
) -> pd.DataFrame:
    """Combine aggregate and selected-client data into one panel table.

    Args:
        aggregate_data: Aggregate DataFrame with ``ds`` and ``y`` columns.
        long_selected_data: Selected-client long DataFrame with ``unique_id``, ``ds``, and ``y``.
        include_aggregate: Whether to prepend the aggregate series as ``aggregate_total``.
        max_client_series: Optional number of highest-total-load selected clients to keep.

    Returns:
        Panel DataFrame with ``unique_id``, ``ds``, and ``y`` columns.

    Raises:
        ValueError: If required columns are missing or no rows remain.
    """
    _validate_columns(aggregate_data, {"ds", "y"}, "aggregate_data")
    _validate_columns(long_selected_data, {"unique_id", "ds", "y"}, "long_selected_data")

    client_data = long_selected_data[["unique_id", "ds", "y"]].copy()
    if max_client_series is not None:
        if max_client_series < 1:
            raise ValueError("max_client_series must be at least 1 when provided")
        selected_clients = (
            client_data.groupby("unique_id", observed=True)["y"]
            .sum()
            .sort_values(ascending=False)
            .head(max_client_series)
            .index
        )
        client_data = client_data[client_data["unique_id"].isin(selected_clients)].copy()

    frames = []
    if include_aggregate:
        aggregate_panel = aggregate_data[["ds", "y"]].copy()
        aggregate_panel.insert(0, "unique_id", "aggregate_total")
        frames.append(aggregate_panel)
    frames.append(client_data)

    panel = pd.concat(frames, ignore_index=True)
    if panel.empty:
        raise ValueError("No panel rows available for baseline evaluation")

    panel["ds"] = pd.to_datetime(panel["ds"], errors="raise")
    panel["y"] = panel["y"].astype(float)
    return panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def _validate_columns(data: pd.DataFrame, required_columns: set[str], data_name: str) -> None:
    """Validate that a DataFrame contains required columns.

    Args:
        data: DataFrame to validate.
        required_columns: Required column names.
        data_name: Human-readable data name used in errors.

    Raises:
        ValueError: If required columns are missing.
    """
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise ValueError(f"{data_name} is missing columns: {missing_columns}")


def _seasonal_indices(origin_indices: np.ndarray, horizon: int, period: int) -> np.ndarray:
    """Calculate leakage-safe seasonal source indices for target-aligned forecasts.

    Args:
        origin_indices: Integer origin positions in a regular time series.
        horizon: Forecast horizon in steps.
        period: Seasonal period in steps.

    Returns:
        Integer indices for the most recent known observations aligned to the target slot.
    """
    seasonal_offset = ((horizon - 1) // period + 1) * period
    return origin_indices + horizon - seasonal_offset


def make_baseline_predictions(
    panel_data: pd.DataFrame,
    horizons: list[int],
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    daily_period_steps: int = 96,
    weekly_period_steps: int = 672,
) -> pd.DataFrame:
    """Generate leakage-safe baseline predictions for a panel time-series dataset.

    Args:
        panel_data: DataFrame with ``unique_id``, ``ds``, and ``y`` columns.
        horizons: Forecast horizons in 15-minute steps.
        evaluation_start: First target timestamp to evaluate.
        evaluation_end: Last target timestamp to evaluate.
        daily_period_steps: Number of 15-minute steps in one day.
        weekly_period_steps: Number of 15-minute steps in one week.

    Returns:
        Long prediction table with one row per series, target timestamp, horizon, and model.

    Raises:
        ValueError: If inputs are invalid or no predictions can be generated.
    """
    _validate_columns(panel_data, {"unique_id", "ds", "y"}, "panel_data")
    if daily_period_steps < 1 or weekly_period_steps < 1:
        raise ValueError("Seasonal periods must be positive")

    prediction_frames: list[pd.DataFrame] = []
    for unique_id, series_data in panel_data.groupby("unique_id", observed=True, sort=False):
        series_predictions = _make_series_baseline_predictions(
            unique_id=str(unique_id),
            series_data=series_data,
            horizons=horizons,
            evaluation_start=evaluation_start,
            evaluation_end=evaluation_end,
            daily_period_steps=daily_period_steps,
            weekly_period_steps=weekly_period_steps,
        )
        if not series_predictions.empty:
            prediction_frames.append(series_predictions)

    if not prediction_frames:
        raise ValueError("No baseline predictions were generated for the requested window")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions["series_group"] = np.where(
        predictions["unique_id"].eq("aggregate_total"),
        "aggregate",
        "client",
    )
    return predictions.sort_values(["unique_id", "horizon_steps", "model", "target_ds"]).reset_index(drop=True)


def _make_series_baseline_predictions(
    unique_id: str,
    series_data: pd.DataFrame,
    horizons: list[int],
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    daily_period_steps: int,
    weekly_period_steps: int,
) -> pd.DataFrame:
    """Generate baseline predictions for one regular time series.

    Args:
        unique_id: Series identifier.
        series_data: DataFrame with ``ds`` and ``y`` columns.
        horizons: Forecast horizons in steps.
        evaluation_start: First target timestamp to evaluate.
        evaluation_end: Last target timestamp to evaluate.
        daily_period_steps: One-day period length in steps.
        weekly_period_steps: One-week period length in steps.

    Returns:
        Prediction table for the series.
    """
    data = series_data[["ds", "y"]].sort_values("ds").reset_index(drop=True)
    values = data["y"].to_numpy(dtype=float)
    timestamps = pd.to_datetime(data["ds"]).reset_index(drop=True)
    rolling_mean_1d = (
        pd.Series(values)
        .rolling(
            daily_period_steps,
            min_periods=daily_period_steps,
        )
        .mean()
    )
    rolling_mean_1w = (
        pd.Series(values)
        .rolling(
            weekly_period_steps,
            min_periods=weekly_period_steps,
        )
        .mean()
    )

    frames: list[pd.DataFrame] = []
    for horizon in horizons:
        if horizon >= len(data):
            continue

        origin_indices = np.arange(0, len(data) - horizon)
        target_indices = origin_indices + horizon
        target_timestamps = timestamps.iloc[target_indices].reset_index(drop=True)
        target_mask = target_timestamps.between(evaluation_start, evaluation_end, inclusive="both")
        if not target_mask.any():
            continue

        origin_indices = origin_indices[target_mask.to_numpy()]
        target_indices = target_indices[target_mask.to_numpy()]
        base_rows = pd.DataFrame(
            {
                "unique_id": unique_id,
                "horizon_steps": horizon,
                "horizon_label": format_horizon_label(horizon),
                "origin_ds": timestamps.iloc[origin_indices].to_numpy(),
                "target_ds": timestamps.iloc[target_indices].to_numpy(),
                "y_origin": values[origin_indices],
                "y_true": values[target_indices],
            }
        )

        model_predictions = {
            "last_value": values[origin_indices],
            "seasonal_naive_1d": _values_at_indices(
                values,
                _seasonal_indices(origin_indices, horizon, daily_period_steps),
            ),
            "seasonal_naive_1w": _values_at_indices(
                values,
                _seasonal_indices(origin_indices, horizon, weekly_period_steps),
            ),
            "rolling_mean_1d": rolling_mean_1d.iloc[origin_indices].to_numpy(dtype=float),
            "rolling_mean_1w": rolling_mean_1w.iloc[origin_indices].to_numpy(dtype=float),
        }

        for model_name, y_pred in model_predictions.items():
            model_rows = base_rows.copy()
            model_rows["model"] = model_name
            model_rows["y_pred"] = y_pred
            model_rows = model_rows.dropna(subset=["y_pred"])
            if not model_rows.empty:
                frames.append(model_rows)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _values_at_indices(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Return values at valid indices and NaN at invalid negative indices.

    Args:
        values: Source value array.
        indices: Integer indices, potentially containing negative values.

    Returns:
        Float array with NaN where indices are invalid.
    """
    output = np.full(shape=len(indices), fill_value=np.nan, dtype=float)
    valid_mask = (indices >= 0) & (indices < len(values))
    output[valid_mask] = values[indices[valid_mask]]
    return output


def build_best_model_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Find the lowest-WAPE baseline for each horizon and series group.

    Args:
        metrics: Metrics table with ``horizon_steps``, ``series_group``, ``model``, and ``wape``.

    Returns:
        DataFrame containing one best row per horizon and series group.
    """
    required_columns = {"horizon_steps", "horizon_label", "series_group", "model", "wape"}
    _validate_columns(metrics, required_columns, "metrics")
    sorted_metrics = metrics.sort_values(
        ["series_group", "horizon_steps", "wape", "mae"],
        na_position="last",
    )
    return (
        sorted_metrics.groupby(["series_group", "horizon_steps"], as_index=False, sort=False)
        .head(1)
        .reset_index(drop=True)
    )


def sample_predictions(
    predictions: pd.DataFrame,
    max_rows_per_group: int = 50,
) -> pd.DataFrame:
    """Create a compact deterministic prediction sample for CSV inspection.

    Args:
        predictions: Full prediction table.
        max_rows_per_group: Number of rows to keep per series/horizon/model group.

    Returns:
        Sampled prediction table.

    Raises:
        ValueError: If ``max_rows_per_group`` is less than one.
    """
    if max_rows_per_group < 1:
        raise ValueError("max_rows_per_group must be at least 1")
    return (
        predictions.sort_values(["unique_id", "horizon_steps", "model", "target_ds"])
        .groupby(["unique_id", "horizon_steps", "model"], as_index=False, group_keys=False)
        .head(max_rows_per_group)
        .reset_index(drop=True)
    )


def render_baseline_report(
    aggregate_metrics: pd.DataFrame,
    best_models: pd.DataFrame,
    manifest: dict[str, object],
) -> str:
    """Render the baseline model report.

    Args:
        aggregate_metrics: Metrics aggregated by series group, horizon, and model.
        best_models: Lowest-WAPE model table by horizon and series group.
        manifest: Baseline run metadata.

    Returns:
        Markdown report text.
    """
    metric_preview = aggregate_metrics.sort_values(
        ["series_group", "horizon_steps", "wape", "mae"],
        na_position="last",
    ).head(30)

    lines = [
        "# baseline stage Baseline Forecasting Report",
        "",
        "## Purpose",
        "",
        (
            "This report evaluates leakage-safe baseline forecasts for aggregate "
            "electricity demand and selected smart-meter client series. These baselines "
            "become the benchmark that all later ML, statistical, and neural models must beat."
        ),
        "",
        "## EDA-informed design decisions",
        "",
        "- The aggregate 15-minute series is continuous, so chronological target windows can use the native grid.",
        "- The final partial day is excluded by default when the raw series ends before a full day is available.",
        (
            "- Daily and weekly seasonal baselines are included because EDA showed strong autocorrelation at 96 and "
            "672 lags."
        ),
        "- WAPE and sMAPE are emphasized because individual clients may contain zero or near-zero intervals.",
        "- Seasonal predictions are target-slot aligned but only use values available at the forecast origin.",
        "",
        "## Evaluation setup",
        "",
        f"- **Evaluation start**: {manifest['evaluation_window']['start']}",
        f"- **Evaluation end**: {manifest['evaluation_window']['end']}",
        f"- **Evaluation days requested**: {manifest['parameters']['evaluation_days']}",
        f"- **Excluded partial final day**: {manifest['evaluation_window']['excluded_partial_final_day']}",
        f"- **Horizons**: {', '.join(str(item) for item in manifest['parameters']['horizons'])} steps",
        f"- **Series evaluated**: {manifest['data']['series_count']}",
        f"- **Prediction rows**: {manifest['data']['prediction_rows']}",
        "",
        "## Baseline models",
        "",
    ]
    for model_name, description in BASELINE_MODEL_DESCRIPTIONS.items():
        lines.append(f"- **{model_name}**: {description}")

    lines.extend(
        [
            "",
            "## Best baseline by WAPE",
            "",
            best_models.to_markdown(index=False),
            "",
            "## Metrics preview",
            "",
            metric_preview.to_markdown(index=False),
            "",
            "## Modeling implications",
            "",
            (
                "1. Later feature-based models should beat the best seasonal baseline at each horizon, not only the "
                "last-value baseline."
            ),
            (
                "2. If a later model improves MAE but worsens WAPE on clients, inspect whether large aggregate loads "
                "are dominating training."
            ),
            (
                "3. Use saved baseline predictions for residual diagnostics and anomaly-detection comparisons in "
                "anomaly-detection stage."
            ),
            "",
            "## Generated artifacts",
            "",
        ]
    )
    for name, path in manifest["outputs"].items():
        lines.append(f"- **{name}**: `{path}`")
    lines.append("")
    return "\n".join(lines)
