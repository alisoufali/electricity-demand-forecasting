import pandas as pd
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS, NHITS

from .utils import configure_neural_runtime, validate_neural_accelerator


def choose_input_size(
    horizon_steps: int,
    input_size_multiplier: int,
    min_input_size: int,
    max_input_size: int,
) -> int:
    """Choose a bounded NeuralForecast input size for a horizon.

    Args:
        horizon_steps: Forecast horizon in resampled steps.
        input_size_multiplier: Multiplier applied to the horizon.
        min_input_size: Minimum input window size.
        max_input_size: Maximum input window size.

    Returns:
        Positive input size.

    Raises:
        ValueError: If configuration values are invalid.
    """
    if input_size_multiplier < 1:
        raise ValueError("input_size_multiplier must be at least 1")
    if min_input_size < 1 or max_input_size < 1:
        raise ValueError("min_input_size and max_input_size must be positive")
    if min_input_size > max_input_size:
        raise ValueError("min_input_size cannot exceed max_input_size")
    return min(max(horizon_steps * input_size_multiplier, min_input_size), max_input_size)


def build_neural_models(
    model_names: list[str],
    horizon_steps: int,
    input_size: int,
    max_steps: int,
    learning_rate: float,
    batch_size: int,
    windows_batch_size: int,
    random_state: int,
    accelerator: str,
    devices: int,
) -> list[object]:
    """Build NeuralForecast model objects for one horizon.

    Args:
        model_names: Validated model names, for example ``nhits`` and ``nbeats``.
        horizon_steps: Forecast horizon in resampled steps.
        input_size: Historical input window size.
        max_steps: Maximum neural training steps.
        learning_rate: Optimizer learning rate.
        batch_size: Training batch size.
        windows_batch_size: Number of sampled windows per training batch.
        random_state: Random seed.
        accelerator: PyTorch Lightning accelerator passed through NeuralForecast.
        devices: Number of devices passed through NeuralForecast.

    Returns:
        Instantiated NeuralForecast model objects.
    """

    common_parameters = {
        "h": horizon_steps,
        "input_size": input_size,
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "windows_batch_size": windows_batch_size,
        "random_seed": random_state,
        "scaler_type": "robust",
        "enable_progress_bar": False,
        "accelerator": accelerator,
        "devices": devices,
    }

    model_objects: list[object] = []
    for model_name in model_names:
        if model_name == "nhits":
            model_objects.append(NHITS(**common_parameters))
        elif model_name == "nbeats":
            model_objects.append(NBEATS(**common_parameters))
    return model_objects


def run_neural_cross_validation(
    neural_data: pd.DataFrame,
    model_names: list[str],
    horizon_steps: int,
    input_size: int,
    max_steps: int,
    learning_rate: float,
    batch_size: int,
    windows_batch_size: int,
    val_size: int,
    n_windows: int,
    origin_stride_steps: int,
    random_state: int,
    frequency: str,
    accelerator: str,
    devices: int,
) -> pd.DataFrame:
    """Run NeuralForecast cross-validation for one forecast horizon.

    Args:
        neural_data: DataFrame with columns ``unique_id``, ``ds``, and ``y``.
        model_names: Validated neural model names.
        horizon_steps: Forecast horizon in resampled steps.
        input_size: Historical input window length.
        max_steps: Maximum training steps.
        learning_rate: Optimizer learning rate.
        batch_size: Training batch size.
        windows_batch_size: Windows sampled per batch.
        val_size: Validation size passed to NeuralForecast.
        n_windows: Number of sparse cross-validation windows.
        origin_stride_steps: Step size between cross-validation windows.
        random_state: Random seed.
        frequency: Pandas frequency string for the panel.
        accelerator: PyTorch Lightning accelerator.
        devices: Number of devices.

    Returns:
        NeuralForecast cross-validation output in wide prediction format.
    """
    validated_accelerator = validate_neural_accelerator(accelerator)
    configure_neural_runtime(validated_accelerator)

    if n_windows < 1:
        raise ValueError("n_windows must be at least 1")
    if origin_stride_steps < 1:
        raise ValueError("origin_stride_steps must be at least 1")
    if val_size < 0:
        raise ValueError("val_size cannot be negative")

    sorted_data = (
        neural_data[["unique_id", "ds", "y"]]
        .copy()
        .assign(unique_id=lambda data: data["unique_id"].astype(str))
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    models = build_neural_models(
        model_names=model_names,
        horizon_steps=horizon_steps,
        input_size=input_size,
        max_steps=max_steps,
        learning_rate=learning_rate,
        batch_size=batch_size,
        windows_batch_size=windows_batch_size,
        random_state=random_state,
        accelerator=validated_accelerator,
        devices=devices,
    )
    forecaster = NeuralForecast(models=models, freq=frequency)
    return forecaster.cross_validation(
        df=sorted_data,
        val_size=val_size,
        n_windows=n_windows,
        step_size=origin_stride_steps,
        refit=False,
        verbose=False,
    )
