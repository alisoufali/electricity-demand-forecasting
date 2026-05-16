from pathlib import Path

import pandas as pd


def parse_comma_separated_values(value: str, option_name: str) -> list[str]:
    """Parse a comma-separated CLI value into a clean list of strings.

    Args:
        value: Comma-separated values.
        option_name: Human-readable option name used in validation errors.

    Returns:
        Parsed non-empty string values.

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
        ValueError: If the values are missing or invalid.
    """
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values:
        raise ValueError(f"At least one value must be provided for {option_name}")
    invalid = [item for item in values if item < 1]
    if invalid:
        raise ValueError(f"{option_name} values must be positive integers: {invalid}")
    return values


def load_feature_matrix(path: Path) -> pd.DataFrame:
    """Load and validate the supervised feature matrix.

    Args:
        path: Feature matrix Parquet path.

    Returns:
        Validated feature matrix.

    Raises:
        FileNotFoundError: If the feature matrix does not exist.
        ValueError: If required columns are missing or the data is empty.
    """
    if not path.exists():
        raise FileNotFoundError(f"Feature matrix does not exist: {path}")

    data = pd.read_parquet(path)
    if data.empty:
        raise ValueError(f"Feature matrix is empty: {path}")

    required_columns = {
        "unique_id",
        "series_group",
        "origin_ds",
        "target_ds",
        "horizon_steps",
        "horizon_label",
        "split",
        "y",
    }
    missing_columns = sorted(required_columns - set(data.columns))
    if missing_columns:
        raise ValueError(f"Feature matrix is missing required columns: {missing_columns}")

    data = data.copy()
    data["origin_ds"] = pd.to_datetime(data["origin_ds"], errors="raise")
    data["target_ds"] = pd.to_datetime(data["target_ds"], errors="raise")
    data["horizon_steps"] = data["horizon_steps"].astype(int)
    data["y"] = data["y"].astype(float)
    return data


def read_baseline_metrics(path: Path) -> pd.DataFrame:
    """Read optional baseline metrics for comparison.

    Args:
        path: Baseline metrics CSV path.

    Returns:
        Baseline metrics table or an empty DataFrame if missing.
    """
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)
