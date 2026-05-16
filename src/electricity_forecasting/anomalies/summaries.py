import pandas as pd


def summarize_anomalies_by_series(anomalies: pd.DataFrame) -> pd.DataFrame:
    """Summarize anomaly counts and severity by series and method.

    Args:
        anomalies: Combined anomaly table.

    Returns:
        Summary table by series and method.
    """
    if anomalies.empty:
        return pd.DataFrame(
            columns=[
                "series_group",
                "unique_id",
                "anomaly_method",
                "anomaly_count",
                "first_anomaly",
                "last_anomaly",
                "max_anomaly_score",
                "mean_anomaly_score",
                "mean_abs_error",
                "mean_absolute_percentage_error",
            ]
        )
    summary = (
        anomalies.groupby(["series_group", "unique_id", "anomaly_method"], as_index=False)
        .agg(
            anomaly_count=("anomaly_score", "size"),
            first_anomaly=("target_ds", "min"),
            last_anomaly=("target_ds", "max"),
            max_anomaly_score=("anomaly_score", "max"),
            mean_anomaly_score=("anomaly_score", "mean"),
            mean_abs_error=("abs_error", "mean"),
            mean_absolute_percentage_error=("absolute_percentage_error", "mean"),
        )
        .sort_values(["anomaly_count", "max_anomaly_score"], ascending=[False, False])
    )
    return summary.reset_index(drop=True)


def summarize_anomaly_methods(anomalies: pd.DataFrame) -> pd.DataFrame:
    """Summarize anomaly counts by method.

    Args:
        anomalies: Combined anomaly table.

    Returns:
        Method summary table.
    """
    if anomalies.empty:
        return pd.DataFrame(
            columns=[
                "anomaly_method",
                "anomaly_count",
                "series_count",
                "max_anomaly_score",
                "mean_anomaly_score",
            ]
        )
    summary = (
        anomalies.groupby("anomaly_method", as_index=False)
        .agg(
            anomaly_count=("anomaly_score", "size"),
            series_count=("unique_id", "nunique"),
            max_anomaly_score=("anomaly_score", "max"),
            mean_anomaly_score=("anomaly_score", "mean"),
        )
        .sort_values("anomaly_count", ascending=False)
    )
    return summary.reset_index(drop=True)


def summarize_pattern_break_days(anomalies: pd.DataFrame) -> pd.DataFrame:
    """Extract a compact table of daily pattern-break anomalies.

    Args:
        anomalies: Combined anomaly table.

    Returns:
        Daily pattern-break table.
    """
    if anomalies.empty:
        return pd.DataFrame(
            columns=[
                "series_group",
                "unique_id",
                "target_ds",
                "daily_value",
                "daily_expected",
                "daily_robust_z",
                "anomaly_score",
            ]
        )
    daily = anomalies[anomalies["anomaly_method"].eq("daily_pattern_break")].copy()
    if daily.empty:
        return summarize_pattern_break_days(daily)
    columns = [
        "series_group",
        "unique_id",
        "target_ds",
        "daily_value",
        "daily_expected",
        "daily_robust_z",
        "anomaly_score",
    ]
    return daily[columns].sort_values("anomaly_score", ascending=False).reset_index(drop=True)
