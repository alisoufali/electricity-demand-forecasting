from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .common import DAY_NAMES, save_current_figure


def plot_aggregate_full_timeseries(aggregate_data: pd.DataFrame, path: Path) -> None:
    """Plot aggregate demand over the full available period.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.
        path: Output figure path.
    """
    daily = aggregate_data.set_index("ds")["y"].resample("D").mean().dropna()
    rolling = daily.rolling(7, min_periods=1).mean()

    plt.figure(figsize=(13, 5))
    plt.plot(daily.index, daily.values, linewidth=0.8, label="Daily mean aggregate load")
    plt.plot(rolling.index, rolling.values, linewidth=1.8, label="7-day rolling mean")
    plt.title("Aggregate electricity demand over time")
    plt.xlabel("Date")
    plt.ylabel("Load")
    plt.legend()
    save_current_figure(path)


def plot_daily_profile(daily_profile: pd.DataFrame, path: Path) -> None:
    """Plot average aggregate load by time of day.

    Args:
        daily_profile: Output of ``build_daily_profile``.
        path: Output figure path.
    """
    plt.figure(figsize=(12, 5))
    plt.plot(daily_profile["hour_decimal"], daily_profile["mean_load"], linewidth=2)
    plt.fill_between(
        daily_profile["hour_decimal"],
        daily_profile["mean_load"] - daily_profile["std_load"],
        daily_profile["mean_load"] + daily_profile["std_load"],
        alpha=0.2,
    )
    plt.title("Average daily aggregate load profile")
    plt.xlabel("Hour of day")
    plt.ylabel("Load")
    plt.xticks(range(0, 25, 2))
    plt.grid(alpha=0.3)
    save_current_figure(path)


def plot_weekly_profile_heatmap(weekly_profile: pd.DataFrame, path: Path) -> None:
    """Plot weekday by 15-minute-slot aggregate load heatmap.

    Args:
        weekly_profile: Output of ``build_weekly_profile``.
        path: Output figure path.
    """
    pivot = weekly_profile.pivot(index="day_of_week", columns="slot_index", values="mean_load").reindex(range(7))

    plt.figure(figsize=(14, 4.8))
    image = plt.imshow(pivot.to_numpy(), aspect="auto", interpolation="nearest")
    plt.colorbar(image, label="Mean load")
    plt.title("Weekly aggregate load heatmap")
    plt.xlabel("15-minute slot of day")
    plt.ylabel("Day of week")
    plt.yticks(range(7), DAY_NAMES)
    plt.xticks(range(0, 97, 16), [str(hour) for hour in range(0, 25, 4)])
    save_current_figure(path)


def plot_monthly_trend(aggregate_data: pd.DataFrame, path: Path) -> None:
    """Plot monthly aggregate demand trend.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.
        path: Output figure path.
    """
    monthly = aggregate_data.set_index("ds")["y"].resample("MS").mean().dropna()

    plt.figure(figsize=(12, 5))
    plt.plot(monthly.index, monthly.values, marker="o", linewidth=1.8)
    plt.title("Monthly mean aggregate electricity demand")
    plt.xlabel("Month")
    plt.ylabel("Mean load")
    plt.grid(alpha=0.3)
    save_current_figure(path)


def plot_rolling_statistics(aggregate_data: pd.DataFrame, path: Path) -> None:
    """Plot aggregate rolling mean and rolling standard deviation.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.
        path: Output figure path.
    """
    series = aggregate_data.set_index("ds")["y"].astype(float)
    rolling_mean = series.rolling(96, min_periods=24).mean().resample("D").mean()
    rolling_std = series.rolling(96, min_periods=24).std().resample("D").mean()

    plt.figure(figsize=(13, 5))
    plt.plot(rolling_mean.index, rolling_mean.values, label="Daily average of 24h rolling mean")
    plt.plot(rolling_std.index, rolling_std.values, label="Daily average of 24h rolling std")
    plt.title("Aggregate rolling mean and volatility")
    plt.xlabel("Date")
    plt.ylabel("Load")
    plt.legend()
    plt.grid(alpha=0.3)
    save_current_figure(path)


def plot_selected_clients_timeseries(
    long_data: pd.DataFrame,
    selected_clients: list[str],
    path: Path,
) -> None:
    """Plot daily mean load for selected individual clients.

    Args:
        long_data: Long DataFrame with columns ``unique_id``, ``ds``, and ``y``.
        selected_clients: Client IDs to include.
        path: Output figure path.
    """
    data = long_data.loc[long_data["unique_id"].isin(selected_clients)].copy()
    daily = data.set_index("ds").groupby("unique_id")["y"].resample("D").mean().reset_index()

    plt.figure(figsize=(13, 5))
    for client in selected_clients:
        client_daily = daily[daily["unique_id"] == client]
        plt.plot(client_daily["ds"], client_daily["y"], linewidth=1, label=client)
    plt.title("Selected client daily mean load")
    plt.xlabel("Date")
    plt.ylabel("Load")
    plt.legend(ncol=2, fontsize=8)
    save_current_figure(path)


def plot_selected_clients_daily_profiles(
    long_data: pd.DataFrame,
    selected_clients: list[str],
    path: Path,
) -> None:
    """Plot daily profiles for selected individual clients.

    Args:
        long_data: Long DataFrame with columns ``unique_id``, ``ds``, and ``y``.
        selected_clients: Client IDs to include.
        path: Output figure path.
    """
    data = long_data.loc[long_data["unique_id"].isin(selected_clients)].copy()
    data["hour_decimal"] = data["ds"].dt.hour + data["ds"].dt.minute / 60.0
    profile = (
        data.groupby(["unique_id", "hour_decimal"], as_index=False)["y"]
        .mean()
        .sort_values(["unique_id", "hour_decimal"])
    )

    plt.figure(figsize=(12, 5))
    for client in selected_clients:
        client_profile = profile[profile["unique_id"] == client]
        plt.plot(client_profile["hour_decimal"], client_profile["y"], linewidth=1.5, label=client)
    plt.title("Selected client average daily profiles")
    plt.xlabel("Hour of day")
    plt.ylabel("Mean load")
    plt.xticks(range(0, 25, 2))
    plt.legend(ncol=2, fontsize=8)
    plt.grid(alpha=0.3)
    save_current_figure(path)


def plot_selected_clients_weekly_heatmap(long_data: pd.DataFrame, path: Path) -> None:
    """Plot weekly heatmap for the selected-client panel average.

    Args:
        long_data: Long DataFrame with columns ``unique_id``, ``ds``, and ``y``.
        path: Output figure path.
    """
    data = long_data.copy()
    data["day_of_week"] = data["ds"].dt.dayofweek
    data["slot_index"] = data["ds"].dt.hour * 4 + data["ds"].dt.minute // 15
    profile = data.groupby(["day_of_week", "slot_index"], as_index=False)["y"].mean()
    pivot = profile.pivot(index="day_of_week", columns="slot_index", values="y").reindex(range(7))

    plt.figure(figsize=(14, 4.8))
    image = plt.imshow(pivot.to_numpy(), aspect="auto", interpolation="nearest")
    plt.colorbar(image, label="Mean selected-client load")
    plt.title("Selected-client panel weekly heatmap")
    plt.xlabel("15-minute slot of day")
    plt.ylabel("Day of week")
    plt.yticks(range(7), DAY_NAMES)
    plt.xticks(range(0, 97, 16), [str(hour) for hour in range(0, 25, 4)])
    save_current_figure(path)


def plot_autocorrelation(autocorrelation: pd.DataFrame, path: Path) -> None:
    """Plot aggregate autocorrelation by lag.

    Args:
        autocorrelation: DataFrame with lag and autocorrelation columns.
        path: Output figure path.
    """
    plt.figure(figsize=(13, 5))
    plt.plot(autocorrelation["lag"], autocorrelation["autocorrelation"], linewidth=1)
    for lag, label in [(96, "1 day"), (672, "1 week")]:
        if lag <= int(autocorrelation["lag"].max()):
            plt.axvline(lag, linestyle="--", linewidth=1, label=label)
    plt.title("Aggregate autocorrelation by 15-minute lag")
    plt.xlabel("Lag steps")
    plt.ylabel("Autocorrelation")
    plt.legend()
    plt.grid(alpha=0.3)
    save_current_figure(path)


def plot_anomaly_candidate_days(
    aggregate_data: pd.DataFrame,
    anomaly_days: pd.DataFrame,
    path: Path,
) -> None:
    """Plot daily aggregate totals and highlight candidate anomaly days.

    Args:
        aggregate_data: Aggregate DataFrame with columns ``ds`` and ``y``.
        anomaly_days: Candidate anomaly table from ``build_anomaly_candidate_days``.
        path: Output figure path.
    """
    daily = aggregate_data.set_index("ds")["y"].resample("D").sum().dropna()
    top_days = pd.to_datetime(anomaly_days["ds"]).dt.normalize() if not anomaly_days.empty else []

    plt.figure(figsize=(13, 5))
    plt.plot(daily.index, daily.values, linewidth=1, label="Daily total load")
    if len(top_days) > 0:
        highlighted = daily.loc[daily.index.normalize().isin(top_days)]
        plt.scatter(highlighted.index, highlighted.values, s=35, label="Candidate anomaly day")
    plt.title("Candidate anomalous days in aggregate demand")
    plt.xlabel("Date")
    plt.ylabel("Daily total load")
    plt.legend()
    plt.grid(alpha=0.3)
    save_current_figure(path)
