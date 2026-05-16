from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .common import save_current_figure


def plot_anomaly_forecast_examples(
    predictions: pd.DataFrame,
    anomalies: pd.DataFrame,
    path: Path,
    max_points: int = 672,
) -> None:
    """Plot forecast residual anomaly examples.

    Args:
        predictions: Prediction table with actual and forecast values.
        anomalies: Combined anomaly table.
        path: Output PNG path.
        max_points: Maximum recent points plotted for each selected example.
    """
    if predictions.empty or anomalies.empty:
        return

    residual_anomalies = anomalies[anomalies["anomaly_method"].eq("forecast_residual")].copy()
    if residual_anomalies.empty:
        return

    residual_anomalies = residual_anomalies.sort_values("anomaly_score", ascending=False)
    example_rows = residual_anomalies.drop_duplicates(["series_group", "unique_id", "model", "horizon_steps"]).head(3)
    if example_rows.empty:
        return

    figure, axes = plt.subplots(
        len(example_rows),
        1,
        figsize=(14, max(4, 3.8 * len(example_rows))),
        sharex=False,
    )
    if len(example_rows) == 1:
        axes = [axes]

    prediction_data = predictions.copy()
    prediction_data["target_ds"] = pd.to_datetime(prediction_data["target_ds"], errors="raise")
    anomaly_data = residual_anomalies.copy()
    anomaly_data["target_ds"] = pd.to_datetime(anomaly_data["target_ds"], errors="raise")

    for axis, (_, example) in zip(axes, example_rows.iterrows(), strict=False):
        unique_id = str(example["unique_id"])
        model = str(example["model"])
        horizon_steps = int(example["horizon_steps"])
        subset = prediction_data[
            prediction_data["unique_id"].astype(str).eq(unique_id)
            & prediction_data["model"].astype(str).eq(model)
            & prediction_data["horizon_steps"].eq(horizon_steps)
        ].sort_values("target_ds")
        if subset.empty:
            continue
        top_time = pd.Timestamp(example["target_ds"])
        around = subset[subset["target_ds"].le(top_time)].tail(max_points)
        if around.empty:
            around = subset.head(max_points)
        marked = anomaly_data[
            anomaly_data["unique_id"].astype(str).eq(unique_id)
            & anomaly_data["model"].astype(str).eq(model)
            & anomaly_data["horizon_steps"].eq(horizon_steps)
            & anomaly_data["target_ds"].isin(around["target_ds"])
        ]

        axis.plot(around["target_ds"], around["y_true"], linewidth=1.4, label="actual")
        axis.plot(around["target_ds"], around["y_pred"], linewidth=1.1, label="forecast")
        if not marked.empty:
            axis.scatter(
                marked["target_ds"],
                marked["y_true"],
                s=35,
                label="residual anomaly",
                zorder=4,
            )
        horizon_label = str(example["horizon_label"])
        axis.set_title(f"{unique_id} — {horizon_label} residual anomalies")
        axis.set_xlabel("Target timestamp")
        axis.set_ylabel("Load")
        axis.grid(alpha=0.25)
        axis.legend(loc="best")

    save_current_figure(path)


def plot_daily_pattern_break_examples(anomalies: pd.DataFrame, path: Path) -> None:
    """Plot detected daily pattern-break observed versus expected values.

    Args:
        anomalies: Combined anomaly table.
        path: Output PNG path.
    """
    if anomalies.empty:
        return
    daily = anomalies[anomalies["anomaly_method"].eq("daily_pattern_break")].copy()
    if daily.empty:
        return
    daily["target_ds"] = pd.to_datetime(daily["target_ds"], errors="raise")
    selected = daily.sort_values("anomaly_score", ascending=False).head(30)
    labels = selected["unique_id"].astype(str) + "\n" + selected["target_ds"].dt.strftime("%Y-%m-%d")

    plt.figure(figsize=(14, 6))
    positions = range(len(selected))
    plt.plot(positions, selected["daily_value"], marker="o", linewidth=1.5, label="observed daily total")
    plt.plot(
        positions,
        selected["daily_expected"],
        marker="o",
        linewidth=1.5,
        label="trailing expected daily total",
    )
    plt.xticks(list(positions), labels, rotation=70, ha="right", fontsize=8)
    plt.title("Top daily pattern-break anomalies")
    plt.xlabel("Series and date")
    plt.ylabel("Daily total load")
    plt.grid(alpha=0.25)
    plt.legend(loc="best")
    save_current_figure(path)
