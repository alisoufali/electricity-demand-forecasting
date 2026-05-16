import numpy as np
import pandas as pd


def build_empty_anomaly_table() -> pd.DataFrame:
    """Build an empty anomaly table with the canonical schema.

    Returns:
        Empty anomaly DataFrame.
    """
    return pd.DataFrame(columns=get_anomaly_columns())


def get_anomaly_columns() -> list[str]:
    """Return canonical anomaly output columns.

    Returns:
        Ordered anomaly output column names.
    """
    return [
        "anomaly_method",
        "anomaly_reason",
        "series_group",
        "unique_id",
        "model",
        "horizon_steps",
        "horizon_label",
        "origin_ds",
        "target_ds",
        "y_true",
        "y_pred",
        "residual",
        "abs_error",
        "absolute_percentage_error",
        "residual_robust_z",
        "residual_robust_z_abs",
        "rolling_z",
        "rolling_mean",
        "rolling_std",
        "daily_value",
        "daily_expected",
        "daily_robust_z",
        "anomaly_score",
    ]


def select_anomaly_columns(anomalies: pd.DataFrame) -> pd.DataFrame:
    """Select canonical anomaly columns and sort by severity.

    Args:
        anomalies: Anomaly table with extra intermediate columns.

    Returns:
        Canonical anomaly table.
    """
    output = anomalies.copy()
    for column in get_anomaly_columns():
        if column not in output.columns:
            output[column] = np.nan
    return (
        output[get_anomaly_columns()]
        .sort_values(["anomaly_score", "target_ds"], ascending=[False, True])
        .reset_index(drop=True)
    )


def combine_and_limit_anomalies(
    anomaly_tables: list[pd.DataFrame],
    max_rows: int | None,
) -> pd.DataFrame:
    """Combine anomaly tables and apply an optional global row cap.

    Args:
        anomaly_tables: Individual method anomaly tables.
        max_rows: Optional maximum number of rows retained after severity sorting.

    Returns:
        Combined anomaly table.
    """
    non_empty = [table for table in anomaly_tables if not table.empty]
    if not non_empty:
        return build_empty_anomaly_table()
    combined = pd.concat(non_empty, ignore_index=True)
    combined = select_anomaly_columns(combined)
    if max_rows is not None:
        combined = combined.head(max_rows).copy()
    return combined.reset_index(drop=True)
