from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .common import save_current_figure


def plot_baseline_forecast_examples(
    predictions: pd.DataFrame,
    output_path: Path,
    unique_id: str = "aggregate_total",
    max_points: int = 672,
) -> Path:
    """Plot actual values against the best-looking baseline examples for one series.

    Args:
        predictions: Prediction table with target timestamps, actual values, and predictions.
        output_path: Destination image path.
        unique_id: Series identifier to plot.
        max_points: Maximum target points to draw per horizon/model subset.

    Returns:
        The written image path.

    Raises:
        ValueError: If no predictions are available for the requested series.
    """
    selected = predictions[predictions["unique_id"].eq(unique_id)].copy()
    if selected.empty:
        raise ValueError(f"No predictions available for baseline plot series: {unique_id}")

    horizons = sorted(selected["horizon_steps"].unique().tolist())
    figure, axes = plt.subplots(len(horizons), 1, figsize=(14, 4 * len(horizons)), sharex=False)
    if len(horizons) == 1:
        axes = [axes]

    preferred_models = ["seasonal_naive_1w", "seasonal_naive_1d", "last_value"]
    for axis, horizon in zip(axes, horizons, strict=True):
        horizon_data = selected[selected["horizon_steps"].eq(horizon)].copy()
        model_name = next(model for model in preferred_models if model in set(horizon_data["model"].unique()))
        model_data = horizon_data[horizon_data["model"].eq(model_name)].sort_values("target_ds").tail(max_points)
        axis.plot(model_data["target_ds"], model_data["y_true"], label="actual")
        axis.plot(model_data["target_ds"], model_data["y_pred"], label=model_name)
        horizon_label = model_data["horizon_label"].iloc[0]
        axis.set_title(f"{unique_id}: {horizon_label} baseline forecast example")
        axis.set_ylabel("Load")
        axis.legend()
        axis.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Target timestamp")
    figure.autofmt_xdate()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_ml_forecast_examples(
    predictions: pd.DataFrame,
    output_path: Path,
    unique_id: str = "aggregate_total",
    max_points_per_horizon: int = 672,
) -> Path:
    """Plot ML forecast examples for one series across horizons.

    Args:
        predictions: Prediction table with target timestamps, actuals, and forecasts.
        output_path: Destination PNG path.
        unique_id: Series ID to plot.
        max_points_per_horizon: Maximum target points to draw for each horizon.

    Returns:
        Output path.

    Raises:
        ValueError: If the requested series is not present in predictions.
    """
    selected = predictions[predictions["unique_id"].eq(unique_id)].copy()
    if selected.empty:
        raise ValueError(f"No ML predictions found for series {unique_id!r}")

    horizons = sorted(selected["horizon_steps"].unique())
    figure, axes = plt.subplots(
        len(horizons),
        1,
        figsize=(13, max(4, 3.2 * len(horizons))),
        sharex=False,
    )
    if len(horizons) == 1:
        axes = [axes]

    for axis, horizon in zip(axes, horizons, strict=True):
        subset = selected[selected["horizon_steps"].eq(horizon)].sort_values("target_ds")
        subset = subset.head(max_points_per_horizon)
        horizon_label = str(subset["horizon_label"].iloc[0])
        axis.plot(subset["target_ds"], subset["y_true"], linewidth=1.5, label="actual")
        axis.plot(subset["target_ds"], subset["y_pred"], linewidth=1.2, label="LightGBM")
        axis.set_title(f"{unique_id} — {horizon_label} ML forecast example")
        axis.set_xlabel("Target timestamp")
        axis.set_ylabel("Load")
        axis.grid(alpha=0.3)
        axis.legend()

    save_current_figure(output_path)
    return output_path


def plot_statistical_forecast_examples(predictions: pd.DataFrame, path: Path) -> None:
    """Plot selected statistical forecast examples.

    Args:
        predictions: Prediction table with ``target_ds``, ``y_true``, ``y_pred``,
            ``model``, ``horizon_label``, and ``unique_id``.
        path: Output figure path.
    """
    if predictions.empty:
        return
    required_columns = {"target_ds", "y_true", "y_pred", "model", "horizon_label", "unique_id"}
    missing_columns = sorted(required_columns - set(predictions.columns))
    if missing_columns:
        raise ValueError(f"Statistical prediction plot input is missing columns: {missing_columns}")

    data = predictions.copy()
    data["target_ds"] = pd.to_datetime(data["target_ds"], errors="raise")
    preferred_series = "aggregate_total"
    if preferred_series in set(data["unique_id"].astype(str)):
        data = data[data["unique_id"].astype(str).eq(preferred_series)].copy()
    else:
        first_series = sorted(str(item) for item in data["unique_id"].dropna().unique())[0]
        data = data[data["unique_id"].astype(str).eq(first_series)].copy()

    selected_horizons = list(data["horizon_label"].dropna().astype(str).unique())[:3]
    selected_models = list(data["model"].dropna().astype(str).unique())[:3]
    plot_data = data[
        data["horizon_label"].astype(str).isin(selected_horizons) & data["model"].astype(str).isin(selected_models)
    ].copy()
    if plot_data.empty:
        return

    figure_count = len(selected_horizons)
    fig, axes = plt.subplots(figure_count, 1, figsize=(13, max(4, 3.8 * figure_count)))
    if figure_count == 1:
        axes = [axes]

    for axis, horizon_label in zip(axes, selected_horizons, strict=False):
        horizon_data = plot_data[plot_data["horizon_label"].astype(str).eq(horizon_label)].sort_values("target_ds")
        actual = horizon_data.drop_duplicates("target_ds").sort_values("target_ds")
        axis.plot(actual["target_ds"], actual["y_true"], linewidth=1.8, label="actual")
        for model_name, grouped_model_data in horizon_data.groupby("model", observed=True):
            sorted_model_data = grouped_model_data.sort_values("target_ds")
            axis.plot(
                sorted_model_data["target_ds"],
                sorted_model_data["y_pred"],
                linewidth=1.1,
                alpha=0.85,
                label=str(model_name),
            )
        axis.set_title(f"Statistical forecast example — {horizon_label}")
        axis.set_xlabel("Target timestamp")
        axis.set_ylabel("Load")
        axis.grid(alpha=0.25)
        axis.legend(loc="best")

    save_current_figure(path)


def plot_neural_forecast_examples(predictions: pd.DataFrame, path: Path) -> None:
    """Plot selected neural forecast examples.

    Args:
        predictions: Prediction table with ``target_ds``, ``y_true``, ``y_pred``,
            ``model``, ``horizon_label``, and ``unique_id``.
        path: Output figure path.
    """
    if predictions.empty:
        return
    required_columns = {"target_ds", "y_true", "y_pred", "model", "horizon_label", "unique_id"}
    missing_columns = sorted(required_columns - set(predictions.columns))
    if missing_columns:
        raise ValueError(f"Neural prediction plot input is missing columns: {missing_columns}")

    data = predictions.copy()
    data["target_ds"] = pd.to_datetime(data["target_ds"], errors="raise")
    preferred_series = "aggregate_total"
    if preferred_series in set(data["unique_id"].astype(str)):
        data = data[data["unique_id"].astype(str).eq(preferred_series)].copy()
    else:
        first_series = sorted(str(item) for item in data["unique_id"].dropna().unique())[0]
        data = data[data["unique_id"].astype(str).eq(first_series)].copy()

    selected_horizons = list(data["horizon_label"].dropna().astype(str).unique())[:3]
    selected_models = list(data["model"].dropna().astype(str).unique())[:3]
    plot_data = data[
        data["horizon_label"].astype(str).isin(selected_horizons) & data["model"].astype(str).isin(selected_models)
    ].copy()
    if plot_data.empty:
        return

    figure_count = len(selected_horizons)
    _, axes = plt.subplots(figure_count, 1, figsize=(13, max(4, 3.8 * figure_count)))
    if figure_count == 1:
        axes = [axes]

    for axis, horizon_label in zip(axes, selected_horizons, strict=False):
        horizon_data = plot_data[plot_data["horizon_label"].astype(str).eq(horizon_label)].sort_values("target_ds")
        actual = horizon_data.drop_duplicates("target_ds").sort_values("target_ds")
        axis.plot(actual["target_ds"], actual["y_true"], linewidth=1.8, label="actual")
        for model_name, grouped_model_data in horizon_data.groupby("model", observed=True):
            sorted_model_data = grouped_model_data.sort_values("target_ds")
            axis.plot(
                sorted_model_data["target_ds"],
                sorted_model_data["y_pred"],
                linewidth=1.1,
                alpha=0.85,
                label=str(model_name),
            )
        axis.set_title(f"Neural forecast example — {horizon_label}")
        axis.set_xlabel("Target timestamp")
        axis.set_ylabel("Load")
        axis.grid(alpha=0.25)
        axis.legend(loc="best")

    save_current_figure(path)
