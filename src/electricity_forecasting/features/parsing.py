import json
from pathlib import Path

import pandas as pd


def parse_positive_int_list(value: str, option_name: str) -> list[int]:
    """Parse comma-separated positive integers for feature CLI options.

    Args:
        value: Comma-separated integer string, for example ``"1,4,96"``.
        option_name: Human-readable option name used in error messages.

    Returns:
        Sorted unique positive integers.

    Raises:
        ValueError: If the parsed values are empty or not positive.
    """
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values:
        raise ValueError(f"At least one value must be provided for {option_name}")
    invalid_values = [item for item in values if item < 1]
    if invalid_values:
        raise ValueError(f"{option_name} values must be positive integers: {invalid_values}")
    return values


def load_baseline_evaluation_window(path: Path) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Load the baseline stage evaluation window from its manifest if available.

    Args:
        path: Path to ``reports/baseline_manifest.json``.

    Returns:
        Tuple of optional ``(evaluation_start, evaluation_end)`` timestamps.
    """
    if not path.exists():
        return None, None

    data = json.loads(path.read_text(encoding="utf-8"))
    window = data.get("evaluation_window", {})
    start_raw = window.get("start")
    end_raw = window.get("end")
    start = pd.Timestamp(start_raw) if start_raw else None
    end = pd.Timestamp(end_raw) if end_raw else None
    return start, end
