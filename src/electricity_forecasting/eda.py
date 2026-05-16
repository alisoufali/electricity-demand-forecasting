from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = {"ds", "y"}
MIN_ANOMALY_WINDOW_DAYS = 3
SPARSE_CLIENT_ZERO_RATIO = 0.5


def read_timeseries(path: Path, required_columns: set[str] | None = None) -> pd.DataFrame:
    """Read a Parquet time-series artifact and normalize its timestamp column.

    Args:
        path: Path to the Parquet file.
        required_columns: Optional set of columns that must exist in the file.

    Returns:
        DataFrame sorted by timestamp, and by ``unique_id`` when present.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If required columns are missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    data = pd.read_parquet(path)
    if "ds" not in data.columns:
        raise ValueError(f"File must contain a 'ds' timestamp column: {path}")

    if required_columns:
        missing_columns = sorted(required_columns - set(data.columns))
        if missing_columns:
            raise ValueError(f"Missing columns in {path}: {missing_columns}")

    data = data.copy()
    data["ds"] = pd.to_datetime(data["ds"], errors="raise")
    sort_columns = ["ds"]
    if "unique_id" in data.columns:
        sort_columns = ["unique_id", "ds"]
    return data.sort_values(sort_columns).reset_index(drop=True)


def get_client_columns(wide_data: pd.DataFrame) -> list[str]:
    """Return client columns from a wide time-series dataset.

    Args:
        wide_data: DataFrame with ``ds`` and one column per meter/client.

    Returns:
        List of client columns.
    """
    return [column for column in wide_data.columns if column != "ds"]


def summarize_aggregate_time(aggregate_data: pd.DataFrame) -> pd.DataFrame:
    """Build a one-row summary of the aggregate time series.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.

    Returns:
        Summary table with date range, row count, frequency checks, and load stats.
    """
    diffs = aggregate_data["ds"].diff().dropna()
    expected_step = pd.Timedelta("15min")
    expected_index = pd.date_range(
        start=aggregate_data["ds"].min(),
        end=aggregate_data["ds"].max(),
        freq="15min",
    )
    return pd.DataFrame(
        [
            {
                "row_count": int(len(aggregate_data)),
                "start_timestamp": aggregate_data["ds"].min().isoformat(),
                "end_timestamp": aggregate_data["ds"].max().isoformat(),
                "duplicate_timestamps": int(aggregate_data["ds"].duplicated().sum()),
                "observed_step_count": int(diffs.nunique()),
                "non_15min_step_count": int((diffs != expected_step).sum()),
                "expected_rows_from_range": int(len(expected_index)),
                "missing_timestamp_count": int(len(expected_index) - aggregate_data["ds"].nunique()),
                "mean_load": float(aggregate_data["y"].mean()),
                "median_load": float(aggregate_data["y"].median()),
                "min_load": float(aggregate_data["y"].min()),
                "max_load": float(aggregate_data["y"].max()),
                "std_load": float(aggregate_data["y"].std(ddof=0)),
                "zero_count": int(aggregate_data["y"].eq(0).sum()),
            }
        ]
    )


def summarize_clients(wide_data: pd.DataFrame) -> pd.DataFrame:
    """Compute client-level activity, central tendency, and variability metrics.

    Args:
        wide_data: Wide DataFrame with ``ds`` and one column per meter/client.

    Returns:
        DataFrame with one row per client.
    """
    client_columns = get_client_columns(wide_data)
    values = wide_data[client_columns]
    nonzero_mask = values.ne(0)

    first_nonzero: list[str | None] = []
    last_nonzero: list[str | None] = []
    for client in client_columns:
        active_rows = nonzero_mask[client]
        if active_rows.any():
            first_nonzero.append(wide_data.loc[active_rows, "ds"].iloc[0].isoformat())
            last_nonzero.append(wide_data.loc[active_rows, "ds"].iloc[-1].isoformat())
        else:
            first_nonzero.append(None)
            last_nonzero.append(None)

    summary = pd.DataFrame(
        {
            "client_id": client_columns,
            "mean_load": values.mean().to_numpy(),
            "median_load": values.median().to_numpy(),
            "std_load": values.std(ddof=0).to_numpy(),
            "min_load": values.min().to_numpy(),
            "max_load": values.max().to_numpy(),
            "total_load": values.sum().to_numpy(),
            "zero_ratio": values.eq(0).mean().to_numpy(),
            "nonzero_ratio": nonzero_mask.mean().to_numpy(),
            "coefficient_of_variation": (values.std(ddof=0) / values.mean().replace(0, np.nan)).to_numpy(),
            "first_nonzero_ds": first_nonzero,
            "last_nonzero_ds": last_nonzero,
        }
    )
    return summary.sort_values("total_load", ascending=False).reset_index(drop=True)


def build_daily_profile(aggregate_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate average aggregate load by 15-minute time-of-day slot.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.

    Returns:
        Profile table with average load by time of day.
    """
    data = aggregate_data.copy()
    data["time_of_day"] = data["ds"].dt.strftime("%H:%M")
    data["hour_decimal"] = data["ds"].dt.hour + data["ds"].dt.minute / 60.0
    return (
        data.groupby(["time_of_day", "hour_decimal"], as_index=False)["y"]
        .agg(mean_load="mean", median_load="median", std_load="std")
        .sort_values("hour_decimal")
    )


def build_weekly_profile(aggregate_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate average aggregate load by weekday and time-of-day slot.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.

    Returns:
        Profile table with weekday/time-of-day average load.
    """
    data = aggregate_data.copy()
    data["day_of_week"] = data["ds"].dt.dayofweek
    data["day_name"] = data["ds"].dt.day_name()
    data["time_of_day"] = data["ds"].dt.strftime("%H:%M")
    data["slot_index"] = data["ds"].dt.hour * 4 + data["ds"].dt.minute // 15
    return (
        data.groupby(["day_of_week", "day_name", "time_of_day", "slot_index"], as_index=False)["y"]
        .agg(mean_load="mean", median_load="median", std_load="std")
        .sort_values(["day_of_week", "slot_index"])
    )


def select_clients_for_plots(long_data: pd.DataFrame, max_clients: int) -> list[str]:
    """Select representative high-activity clients from selected long data.

    Args:
        long_data: Long DataFrame with columns ``unique_id``, ``ds``, and ``y``.
        max_clients: Maximum number of clients to return.

    Returns:
        Selected client IDs ordered by mean load.
    """
    if max_clients < 1:
        raise ValueError("max_clients must be at least 1")
    mean_load = long_data.groupby("unique_id")["y"].mean().sort_values(ascending=False)
    return mean_load.head(max_clients).index.tolist()


def build_anomaly_candidate_days(
    aggregate_data: pd.DataFrame,
    window_days: int,
    top_n: int,
) -> pd.DataFrame:
    """Find candidate anomalous days from aggregate daily load deviations.

    The method intentionally stays simple for EDA: daily total load is compared with a
    rolling median baseline, and deviations are scaled by a rolling median absolute deviation.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.
        window_days: Rolling context length in days.
        top_n: Number of candidate days to keep.

    Returns:
        Candidate anomaly table sorted by absolute robust z-score.
    """
    if window_days < MIN_ANOMALY_WINDOW_DAYS:
        raise ValueError("window_days must be at least 3")
    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    daily = (
        aggregate_data.set_index("ds")["y"]
        .resample("D")
        .agg(daily_total="sum", daily_mean="mean", daily_max="max")
        .dropna()
        .reset_index()
    )
    rolling_median = daily["daily_total"].rolling(window_days, min_periods=window_days // 2).median()
    absolute_deviation = (daily["daily_total"] - rolling_median).abs()
    rolling_mad = absolute_deviation.rolling(window_days, min_periods=window_days // 2).median()
    robust_scale = 1.4826 * rolling_mad.replace(0, np.nan)

    daily["rolling_median_total"] = rolling_median
    daily["absolute_deviation"] = absolute_deviation
    daily["robust_z_score"] = (daily["daily_total"] - rolling_median) / robust_scale
    daily["absolute_robust_z_score"] = daily["robust_z_score"].abs()
    daily["direction"] = np.where(daily["robust_z_score"] >= 0, "high", "low")

    candidates = daily.dropna(subset=["absolute_robust_z_score"]).sort_values(
        "absolute_robust_z_score", ascending=False
    )
    return candidates.head(top_n).reset_index(drop=True)


def calculate_autocorrelation(aggregate_data: pd.DataFrame, max_lag: int) -> pd.DataFrame:
    """Calculate aggregate autocorrelation values up to a maximum lag.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.
        max_lag: Maximum lag in 15-minute steps.

    Returns:
        DataFrame with lag and autocorrelation columns.
    """
    if max_lag < 1:
        raise ValueError("max_lag must be at least 1")

    series = aggregate_data["y"].astype(float)
    rows = []
    for lag in range(1, max_lag + 1):
        rows.append({"lag": lag, "autocorrelation": float(series.autocorr(lag=lag))})
    return pd.DataFrame(rows)


def make_key_findings(
    aggregate_summary: pd.DataFrame,
    client_summary: pd.DataFrame,
    anomaly_days: pd.DataFrame,
) -> pd.DataFrame:
    """Create short EDA findings with modeling implications.

    Args:
        aggregate_summary: One-row aggregate summary table.
        client_summary: Client profile summary table.
        anomaly_days: Candidate anomaly day table.

    Returns:
        DataFrame with finding and modeling implication columns.
    """
    summary = aggregate_summary.iloc[0]
    active_clients = int((client_summary["nonzero_ratio"] > 0).sum())
    sparse_clients = int((client_summary["zero_ratio"] > SPARSE_CLIENT_ZERO_RATIO).sum())
    strongest_client = str(client_summary.iloc[0]["client_id"])
    top_anomaly_day = None
    if not anomaly_days.empty:
        top_anomaly_day = anomaly_days.iloc[0]["ds"].date().isoformat()

    findings = [
        {
            "topic": "Data continuity",
            "finding": (
                f"Aggregate series has {int(summary['row_count'])} rows and "
                f"{int(summary['missing_timestamp_count'])} missing 15-minute timestamps."
            ),
            "modeling_implication": "Chronological validation can use the native 15-minute grid.",
        },
        {
            "topic": "Client activity",
            "finding": (
                f"{active_clients} clients have nonzero activity; {sparse_clients} clients are "
                "zero for more than half of the observed rows."
            ),
            "modeling_implication": ("Individual-client models should account for activation and sparsity effects."),
        },
        {
            "topic": "Client concentration",
            "finding": f"The largest selected contributor by total load is {strongest_client}.",
            "modeling_implication": (
                "Aggregate demand can be smoother than individual loads, but high-load clients may dominate errors."
            ),
        },
    ]
    if top_anomaly_day:
        findings.append(
            {
                "topic": "Anomaly candidates",
                "finding": f"The strongest candidate anomalous day is {top_anomaly_day}.",
                "modeling_implication": ("Forecast residuals should be inspected in a later anomaly-detection stage."),
            }
        )
    return pd.DataFrame(findings)


def dataframe_to_markdown(data: pd.DataFrame) -> str:
    """Render a small DataFrame as a markdown table without optional dependencies.

    Args:
        data: DataFrame to render.

    Returns:
        Markdown table string.
    """
    if data.empty:
        return "No rows."

    rendered = data.copy()
    for column in rendered.columns:
        if pd.api.types.is_numeric_dtype(rendered[column]):
            rendered[column] = rendered[column].map(lambda value: f"{value:.6g}")
        else:
            rendered[column] = rendered[column].astype(str)

    columns = [str(column) for column in rendered.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in rendered.to_numpy(dtype=str)]
    return "\n".join([header, separator, *rows])


def render_markdown_report(
    aggregate_summary: pd.DataFrame,
    client_summary: pd.DataFrame,
    key_findings: pd.DataFrame,
    output_files: dict[str, str],
) -> str:
    """Render the EDA report as markdown.

    Args:
        aggregate_summary: One-row aggregate summary table.
        client_summary: Client profile summary table.
        key_findings: Observation and modeling implication table.
        output_files: Mapping of artifact labels to paths.

    Returns:
        Markdown report text.
    """
    summary = aggregate_summary.iloc[0]
    top_clients = client_summary.head(10)[
        ["client_id", "mean_load", "max_load", "zero_ratio", "nonzero_ratio", "total_load"]
    ]

    lines = [
        "# EDA Report",
        "",
        "## Purpose",
        "",
        (
            "This report summarizes exploratory analysis for the processed UCI electricity "
            "smart-meter dataset. The focus is seasonality, trend, client heterogeneity, "
            "data quality signals, and early anomaly candidates."
        ),
        "",
        "## Aggregate time-series summary",
        "",
    ]
    for column, value in summary.items():
        lines.append(f"- **{column}**: {value}")

    lines.extend(
        [
            "",
            "## Key findings and modeling implications",
            "",
            dataframe_to_markdown(key_findings),
            "",
            "## Top clients by total load",
            "",
            dataframe_to_markdown(top_clients),
            "",
            "## Generated artifacts",
            "",
        ]
    )
    for label, path in sorted(output_files.items()):
        lines.append(f"- **{label}**: `{path}`")

    lines.extend(
        [
            "",
            "## Recommended next modeling decisions",
            "",
            "1. Start baseline forecasting on the aggregate series and selected active clients.",
            "2. Use same-time-yesterday and same-time-last-week seasonal naive baselines.",
            "3. Treat zero-heavy or late-activation client behavior carefully before MAPE reporting.",
            "4. Use the candidate anomaly days as qualitative examples in the later anomaly stage.",
            "",
        ]
    )
    return "\n".join(lines)
