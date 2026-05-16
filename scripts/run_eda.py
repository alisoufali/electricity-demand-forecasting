# ruff: noqa: E402
import json
import sys
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from loguru import logger
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from electricity_forecasting.eda import (  # noqa: E402
    EXPECTED_COLUMNS,
    build_anomaly_candidate_days,
    build_daily_profile,
    build_weekly_profile,
    calculate_autocorrelation,
    make_key_findings,
    read_timeseries,
    render_markdown_report,
    select_clients_for_plots,
    summarize_aggregate_time,
    summarize_clients,
)
from electricity_forecasting.plotting import (  # noqa: E402
    plot_aggregate_full_timeseries,
    plot_anomaly_candidate_days,
    plot_autocorrelation,
    plot_daily_profile,
    plot_monthly_trend,
    plot_rolling_statistics,
    plot_selected_clients_daily_profiles,
    plot_selected_clients_timeseries,
    plot_selected_clients_weekly_heatmap,
    plot_weekly_profile_heatmap,
)

console = Console()
app = typer.Typer(add_completion=False, help="Run EDA and generate report artifacts.")

DEFAULT_WIDE_PATH = Path("data/processed/electricity_wide.parquet")
DEFAULT_AGGREGATE_PATH = Path("data/processed/electricity_aggregate.parquet")
DEFAULT_LONG_SELECTED_PATH = Path("data/processed/electricity_long_selected.parquet")
DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_MAX_AUTOCORR_LAG = 672


def ensure_outputs_can_be_written(paths: list[Path], overwrite: bool) -> None:
    """Protect existing EDA outputs unless overwrite is enabled.

    Args:
        paths: Output paths that will be written.
        overwrite: Whether existing outputs may be overwritten.

    Raises:
        FileExistsError: If any target exists and overwrite is false.
    """
    existing_paths = [path for path in paths if path.exists()]
    if existing_paths and not overwrite:
        formatted = "\n".join(f"- {path}" for path in existing_paths)
        raise FileExistsError(f"EDA output files already exist. Re-run with --overwrite to replace them:\n{formatted}")


def write_table(data: pd.DataFrame, path: Path) -> Path:
    """Write a CSV table, creating parent directories first.

    Args:
        data: DataFrame to write.
        path: Destination path.

    Returns:
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    logger.info("Wrote table: {}", path)
    return path


def write_json(data: dict[str, object], path: Path) -> Path:
    """Write a JSON artifact, creating parent directories first.

    Args:
        data: JSON-serializable mapping.
        path: Destination path.

    Returns:
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Wrote JSON: {}", path)
    return path


@app.command()
def main(
    wide_path: Annotated[
        Path,
        typer.Option(
            "--wide-path",
            help="Processed wide Parquet file with ds and one column per client.",
        ),
    ] = DEFAULT_WIDE_PATH,
    aggregate_path: Annotated[
        Path,
        typer.Option(
            "--aggregate-path",
            help="Processed aggregate Parquet file with ds and y columns.",
        ),
    ] = DEFAULT_AGGREGATE_PATH,
    long_selected_path: Annotated[
        Path,
        typer.Option(
            "--long-selected-path",
            help="Processed selected-client long Parquet file with unique_id, ds, y columns.",
        ),
    ] = DEFAULT_LONG_SELECTED_PATH,
    reports_dir: Annotated[
        Path,
        typer.Option(
            "--reports-dir",
            help="Directory where EDA reports, tables, and figures will be written.",
        ),
    ] = DEFAULT_REPORTS_DIR,
    max_clients_plot: Annotated[
        int,
        typer.Option(
            "--max-clients-plot",
            min=1,
            max=20,
            help="Maximum number of selected clients to include in multi-client plots.",
        ),
    ] = 6,
    anomaly_window_days: Annotated[
        int,
        typer.Option(
            "--anomaly-window-days",
            min=3,
            help="Rolling window length for candidate anomaly-day scoring.",
        ),
    ] = 28,
    top_anomaly_days: Annotated[
        int,
        typer.Option(
            "--top-anomaly-days",
            min=1,
            help="Number of candidate anomalous days to write to the anomaly table.",
        ),
    ] = 20,
    max_autocorr_lag: Annotated[
        int,
        typer.Option(
            "--max-autocorr-lag",
            min=1,
            help="Maximum 15-minute lag used for aggregate autocorrelation plot.",
        ),
    ] = DEFAULT_MAX_AUTOCORR_LAG,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing EDA outputs.",
        ),
    ] = False,
) -> None:
    """Run exploratory analysis and write reproducible artifacts."""
    reports_dir = reports_dir.resolve()
    figures_dir = reports_dir / "figures"
    tables_dir = reports_dir / "tables"
    eda_report_path = reports_dir / "eda_report.md"

    output_paths = {
        "eda_report": eda_report_path,
        "eda_manifest": reports_dir / "eda_manifest.json",
        "aggregate_time_summary": tables_dir / "aggregate_time_summary.csv",
        "client_profile_summary": tables_dir / "client_profile_summary.csv",
        "daily_profile_summary": tables_dir / "daily_profile_summary.csv",
        "weekly_profile_summary": tables_dir / "weekly_profile_summary.csv",
        "anomaly_candidate_days": tables_dir / "anomaly_candidate_days.csv",
        "aggregate_autocorrelation": tables_dir / "aggregate_autocorrelation.csv",
        "eda_key_findings": tables_dir / "eda_key_findings.csv",
        "aggregate_full_timeseries": figures_dir / "aggregate_full_timeseries.png",
        "aggregate_daily_profile": figures_dir / "aggregate_daily_profile.png",
        "aggregate_weekly_profile": figures_dir / "aggregate_weekly_profile.png",
        "aggregate_monthly_trend": figures_dir / "aggregate_monthly_trend.png",
        "aggregate_rolling_mean_std": figures_dir / "aggregate_rolling_mean_std.png",
        "selected_clients_timeseries": figures_dir / "selected_clients_timeseries.png",
        "selected_clients_daily_profiles": figures_dir / "selected_clients_daily_profiles.png",
        "selected_clients_weekly_heatmap": figures_dir / "selected_clients_weekly_heatmap.png",
        "autocorrelation_aggregate": figures_dir / "autocorrelation_aggregate.png",
        "anomaly_candidate_days_figure": figures_dir / "anomaly_candidate_days.png",
    }
    ensure_outputs_can_be_written(list(output_paths.values()), overwrite=overwrite)

    logger.info("Reading processed wide data: {}", wide_path)
    wide_data = read_timeseries(wide_path)
    logger.info("Reading aggregate data: {}", aggregate_path)
    aggregate_data = read_timeseries(aggregate_path, required_columns=EXPECTED_COLUMNS)
    logger.info("Reading selected long data: {}", long_selected_path)
    long_selected = read_timeseries(
        long_selected_path,
        required_columns={"unique_id", "ds", "y"},
    )

    logger.info("Building EDA summary tables")
    aggregate_summary = summarize_aggregate_time(aggregate_data)
    client_summary = summarize_clients(wide_data)
    daily_profile = build_daily_profile(aggregate_data)
    weekly_profile = build_weekly_profile(aggregate_data)
    anomaly_days = build_anomaly_candidate_days(
        aggregate_data=aggregate_data,
        window_days=anomaly_window_days,
        top_n=top_anomaly_days,
    )
    autocorrelation = calculate_autocorrelation(
        aggregate_data=aggregate_data,
        max_lag=max_autocorr_lag,
    )
    key_findings = make_key_findings(
        aggregate_summary=aggregate_summary,
        client_summary=client_summary,
        anomaly_days=anomaly_days,
    )

    selected_clients = []
    if not long_selected.empty:
        selected_clients = select_clients_for_plots(long_selected, max_clients=max_clients_plot)

    logger.info("Writing EDA tables")
    write_table(aggregate_summary, output_paths["aggregate_time_summary"])
    write_table(client_summary, output_paths["client_profile_summary"])
    write_table(daily_profile, output_paths["daily_profile_summary"])
    write_table(weekly_profile, output_paths["weekly_profile_summary"])
    write_table(anomaly_days, output_paths["anomaly_candidate_days"])
    write_table(autocorrelation, output_paths["aggregate_autocorrelation"])
    write_table(key_findings, output_paths["eda_key_findings"])

    logger.info("Writing EDA figures")
    plot_aggregate_full_timeseries(aggregate_data, output_paths["aggregate_full_timeseries"])
    plot_daily_profile(daily_profile, output_paths["aggregate_daily_profile"])
    plot_weekly_profile_heatmap(weekly_profile, output_paths["aggregate_weekly_profile"])
    plot_monthly_trend(aggregate_data, output_paths["aggregate_monthly_trend"])
    plot_rolling_statistics(aggregate_data, output_paths["aggregate_rolling_mean_std"])
    plot_selected_clients_weekly_heatmap(
        long_selected,
        output_paths["selected_clients_weekly_heatmap"],
    )
    plot_autocorrelation(autocorrelation, output_paths["autocorrelation_aggregate"])
    plot_anomaly_candidate_days(
        aggregate_data=aggregate_data,
        anomaly_days=anomaly_days,
        path=output_paths["anomaly_candidate_days_figure"],
    )
    if selected_clients:
        plot_selected_clients_timeseries(
            long_data=long_selected,
            selected_clients=selected_clients,
            path=output_paths["selected_clients_timeseries"],
        )
        plot_selected_clients_daily_profiles(
            long_data=long_selected,
            selected_clients=selected_clients,
            path=output_paths["selected_clients_daily_profiles"],
        )

    report_text = render_markdown_report(
        aggregate_summary=aggregate_summary,
        client_summary=client_summary,
        key_findings=key_findings,
        output_files={name: str(path) for name, path in output_paths.items()},
    )
    eda_report_path.parent.mkdir(parents=True, exist_ok=True)
    eda_report_path.write_text(report_text, encoding="utf-8")
    logger.info("Wrote EDA report: {}", eda_report_path)

    manifest = {
        "stage": "EDA",
        "inputs": {
            "wide_path": str(wide_path),
            "aggregate_path": str(aggregate_path),
            "long_selected_path": str(long_selected_path),
        },
        "parameters": {
            "max_clients_plot": max_clients_plot,
            "anomaly_window_days": anomaly_window_days,
            "top_anomaly_days": top_anomaly_days,
            "max_autocorr_lag": max_autocorr_lag,
            "selected_clients_for_plots": selected_clients,
        },
        "outputs": {name: str(path) for name, path in output_paths.items()},
    }
    write_json(manifest, output_paths["eda_manifest"])

    console.print("\n[bold green]EDA complete.[/bold green]")
    console.print(f"Report: [cyan]{eda_report_path}[/cyan]")
    console.print(f"Tables: [cyan]{tables_dir}[/cyan]")
    console.print(f"Figures: [cyan]{figures_dir}[/cyan]")


if __name__ == "__main__":
    app()
