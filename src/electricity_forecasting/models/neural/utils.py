import os

import pandas as pd

from .constants import SUPPORTED_NEURAL_ACCELERATORS, SUPPORTED_NEURAL_MODELS


def parse_comma_separated_values(value: str, option_name: str) -> list[str]:
    """Parse a comma-separated CLI value into clean lowercase strings.

    Args:
        value: Comma-separated values.
        option_name: Human-readable option name used in validation errors.

    Returns:
        Parsed non-empty string values.

    Raises:
        ValueError: If no values are provided.
    """
    values = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError(f"At least one value must be provided for {option_name}")
    return values


def parse_int_values(value: str, option_name: str) -> list[int]:
    """Parse a comma-separated CLI value into sorted positive integers.

    Args:
        value: Comma-separated positive integers.
        option_name: Human-readable option name used in validation errors.

    Returns:
        Sorted unique positive integers.

    Raises:
        ValueError: If no valid values are provided.
    """
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values:
        raise ValueError(f"At least one value must be provided for {option_name}")
    invalid_values = [item for item in values if item < 1]
    if invalid_values:
        raise ValueError(f"{option_name} values must be positive integers: {invalid_values}")
    return values


def validate_neural_models(models: list[str]) -> list[str]:
    """Validate requested NeuralForecast model names.

    Args:
        models: Model names requested by the CLI.

    Returns:
        Validated model names in their input order without duplicates.

    Raises:
        ValueError: If an unsupported model is requested.
    """
    requested_models = []
    for model_name in models:
        normalized = model_name.lower()
        if normalized not in SUPPORTED_NEURAL_MODELS:
            supported = ", ".join(sorted(SUPPORTED_NEURAL_MODELS))
            raise ValueError(f"Unsupported neural model {model_name!r}. Supported: {supported}")
        if normalized not in requested_models:
            requested_models.append(normalized)
    return requested_models


def validate_neural_accelerator(accelerator: str) -> str:
    """Validate the requested NeuralForecast accelerator.

    Args:
        accelerator: Accelerator name requested by the CLI.

    Returns:
        Normalized accelerator name.

    Raises:
        ValueError: If the accelerator is unsupported.
    """
    normalized = accelerator.strip().lower()
    if normalized not in SUPPORTED_NEURAL_ACCELERATORS:
        supported = ", ".join(sorted(SUPPORTED_NEURAL_ACCELERATORS))
        raise ValueError(f"Unsupported neural accelerator {accelerator!r}. Supported: {supported}")
    return normalized


def configure_neural_runtime(accelerator: str) -> None:
    """Configure process-level runtime settings before importing PyTorch models.

    Args:
        accelerator: Validated accelerator name.

    Notes:
        The default CPU mode intentionally hides CUDA devices from PyTorch before
        NeuralForecast imports torch. This prevents PyTorch Lightning from
        auto-selecting an incompatible local GPU/CUDA build.
    """
    if accelerator == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def frequency_to_minutes(frequency: str) -> int:
    """Convert a pandas frequency string to whole minutes.

    Args:
        frequency: Pandas frequency string such as ``"1h"`` or ``"30min"``.

    Returns:
        Frequency length in minutes.

    Raises:
        ValueError: If the frequency cannot be represented as a positive whole minute count.
    """
    delta = pd.Timedelta(pd.tseries.frequencies.to_offset(frequency))
    minutes = int(delta.total_seconds() // 60)
    if minutes < 1 or delta != pd.Timedelta(minutes=minutes):
        raise ValueError(f"Frequency must be a positive whole-minute interval: {frequency}")
    return minutes
