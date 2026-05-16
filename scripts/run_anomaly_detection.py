# ruff: noqa: B008,E402
import sys
from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from rich.console import Console

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from electricity_forecasting.anomalies import (
    build_pattern_break_anomalies,
    build_residual_anomalies,
    build_rolling_observed_anomalies,
    combine_and_limit_anomalies,
    filter_predictions,
    parse_optional_int_values,
    parse_optional_string_values,
    read_prediction_table,
    summarize_anomalies_by_series,
    summarize_anomaly_methods,
    summarize_pattern_break_days,
)
from electricity_forecasting.plotting import (
    plot_anomaly_forecast_examples,
    plot_daily_pattern_break_examples,
)
from electricity_forecasting.schemas import AnomalyDetectionConfig, AnomalyDetectionManifest
from electricity_forecasting.splitting import ensure_outputs_can_be_written

app = typer.Typer(
    add_completion=False,
    help="Run residual, rolling-statistic, and pattern-break anomaly detection.",
)
console = Console()


def write_table(data: pd.DataFrame, path: Path) -> None:
    """Write a CSV table and create its parent directory.

    Args:
        data: Table to write.
        path: Output CSV path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    logger.info("Wrote table: {}", path)


def write_frame_by_suffix(data: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV or Parquet based on its suffix.

    Args:
        data: Table to write.
        path: Output path ending in .csv or .parquet.

    Raises:
        ValueError: If the output suffix is unsupported.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        data.to_csv(path, index=False)
    elif suffix == ".parquet":
        data.to_parquet(path, index=False)
    else:
        raise ValueError(f"Unsupported table output suffix: {path.suffix}")
    logger.info("Wrote table artifact: {}", path)


def write_manifest(manifest: AnomalyDetectionManifest, path: Path) -> None:
    """Write a validated anomaly-detection stage manifest.

    Args:
        manifest: Manifest to write.
        path: Output JSON path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Wrote manifest: {}", path)


def render_anomaly_detection_report(
    anomalies: pd.DataFrame,
    method_summary: pd.DataFrame,
    series_summary: pd.DataFrame,
    pattern_break_days: pd.DataFrame,
    manifest: AnomalyDetectionManifest,
) -> str:
    """Render anomaly detection report.

    Args:
        anomalies: Combined anomaly table.
        method_summary: Summary by anomaly method.
        series_summary: Summary by series and method.
        pattern_break_days: Daily pattern-break table.
        manifest: anomaly-detection stage run manifest.

    Returns:
        Markdown report text.
    """
    lines = [
        "# anomaly-detection stage Anomaly Detection Report",
        "",
        "## Purpose",
        "",
        (
            "This stage converts forecasting residuals and observed consumption patterns into "
            "candidate anomaly events. It is designed as a practical portfolio-grade anomaly "
            "layer rather than a fully automated incident-management system."
        ),
        "",
        "## Input source",
        "",
        f"- **Prediction source**: `{manifest.parameters.prediction_source_path}`",
        f"- **Source name**: {manifest.parameters.prediction_source_name}",
        f"- **Prediction rows loaded**: {manifest.data.get('prediction_rows_loaded')}",
        f"- **Prediction rows scored**: {manifest.data.get('prediction_rows_scored')}",
        f"- **Series scored**: {manifest.data.get('series_count')}",
        "",
        "## Methods",
        "",
        (
            "1. **Forecast residual anomalies**: flags target timestamps where model residuals "
            "are unusually large within the same series/model/horizon group."
        ),
        (
            "2. **Rolling observed z-score anomalies**: flags observed consumption values that "
            "are far outside their own trailing rolling history."
        ),
        (
            "3. **Daily pattern breaks**: flags daily total-load behavior that deviates from a "
            "trailing robust daily expectation."
        ),
        "",
        "## Configuration",
        "",
        f"- **Horizons filter**: {manifest.parameters.horizons}",
        f"- **Models filter**: {manifest.parameters.models}",
        f"- **Series groups filter**: {manifest.parameters.series_groups}",
        f"- **Residual z threshold**: {manifest.parameters.residual_z_threshold}",
        f"- **Percentage error threshold**: {manifest.parameters.percentage_error_threshold}%",
        f"- **Rolling window steps**: {manifest.parameters.rolling_window_steps}",
        f"- **Rolling z threshold**: {manifest.parameters.rolling_z_threshold}",
        f"- **Daily trailing days**: {manifest.parameters.daily_trailing_days}",
        f"- **Daily z threshold**: {manifest.parameters.daily_z_threshold}",
        "",
        "## Anomaly count by method",
        "",
        method_summary.to_markdown(index=False) if not method_summary.empty else "No anomalies found.",
        "",
        "## Highest-severity anomaly examples",
        "",
        anomalies.head(30).to_markdown(index=False) if not anomalies.empty else "No anomalies found.",
        "",
        "## Series-level summary",
        "",
        series_summary.head(40).to_markdown(index=False)
        if not series_summary.empty
        else "No series-level anomalies found.",
        "",
    ]

    if not pattern_break_days.empty:
        lines.extend(
            [
                "## Daily pattern-break examples",
                "",
                pattern_break_days.head(30).to_markdown(index=False),
                "",
            ]
        )

    lines.extend(
        [
            "## Interpretation notes",
            "",
            (
                "- These are candidate anomalies, not automatically confirmed real-world faults. "
                "They need domain review, calendar-event context, and potentially "
                "weather/holiday data."
            ),
            (
                "- Residual anomalies are only as reliable as the forecasting model used as the "
                "residual source. LightGBM is the default because it is the strongest "
                "practical model produced so far."
            ),
            (
                "- Percentage error can exaggerate events for near-zero clients, so WAPE-style "
                "thinking and absolute error columns should be considered together."
            ),
            (
                "- Daily pattern-break detection is retrospective and useful for reporting, but "
                "a live monitoring workflow would need stricter online thresholds and "
                "alert routing."
            ),
            "",
            "## Generated artifacts",
            "",
        ]
    )
    for name, path in manifest.outputs.items():
        lines.append(f"- **{name}**: `{path}`")
    lines.append("")
    return "\n".join(lines)


@app.command()
def main(  # noqa: PLR0913
    prediction_source_path: Path = typer.Option(
        Path("data/interim/ml/ml_predictions.parquet"),
        "--prediction-source-path",
        help="Full prediction artifact used as the primary residual source.",
    ),
    prediction_source_name: str = typer.Option(
        "lightgbm_forecast",
        "--prediction-source-name",
        help="Human-readable prediction-source name written to the manifest.",
    ),
    reports_dir: Path = typer.Option(
        Path("reports"),
        "--reports-dir",
        help="Reports directory for anomaly-detection stage outputs.",
    ),
    output_anomalies_path: Path = typer.Option(
        Path("data/interim/anomalies/anomalies.parquet"),
        "--output-anomalies-path",
        help="Parquet path for the combined anomaly event table.",
    ),
    horizons: str | None = typer.Option(
        None,
        "--horizons",
        help="Optional comma-separated forecast horizons to score, e.g. 4,96,672.",
    ),
    models: str | None = typer.Option(
        None,
        "--models",
        help="Optional comma-separated model names to score.",
    ),
    series_groups: str | None = typer.Option(
        None,
        "--series-groups",
        help="Optional comma-separated series groups, e.g. aggregate,client.",
    ),
    max_client_series: int | None = typer.Option(
        None,
        "--max-client-series",
        min=1,
        help="Optional cap on client series ranked by absolute target volume.",
    ),
    residual_z_threshold: float = typer.Option(
        4.0,
        "--residual-z-threshold",
        min=0.1,
        help="Absolute robust residual z-score threshold.",
    ),
    percentage_error_threshold: float = typer.Option(
        60.0,
        "--percentage-error-threshold",
        min=0.1,
        help="Absolute percentage error threshold for residual anomalies.",
    ),
    rolling_window_steps: int = typer.Option(
        672,
        "--rolling-window-steps",
        min=4,
        help="Trailing rolling window for observed-value anomaly scoring.",
    ),
    rolling_min_periods: int = typer.Option(
        96,
        "--rolling-min-periods",
        min=2,
        help="Minimum shifted observations for rolling observed-value scoring.",
    ),
    rolling_z_threshold: float = typer.Option(
        5.0,
        "--rolling-z-threshold",
        min=0.1,
        help="Absolute rolling z-score threshold.",
    ),
    daily_z_threshold: float = typer.Option(
        4.0,
        "--daily-z-threshold",
        min=0.1,
        help="Absolute robust z-score threshold for daily pattern breaks.",
    ),
    daily_trailing_days: int = typer.Option(
        21,
        "--daily-trailing-days",
        min=3,
        help="Trailing days used as daily pattern-break reference window.",
    ),
    daily_min_periods: int = typer.Option(
        7,
        "--daily-min-periods",
        min=2,
        help="Minimum previous days required before daily pattern-break scoring.",
    ),
    preferred_observed_horizon_steps: int | None = typer.Option(
        4,
        "--preferred-observed-horizon-steps",
        help="Horizon used to deduplicate actuals for rolling and daily methods.",
    ),
    preferred_observed_model: str | None = typer.Option(
        None,
        "--preferred-observed-model",
        help="Model used to deduplicate actuals for rolling and daily methods.",
    ),
    max_anomaly_rows: int | None = typer.Option(
        10000,
        "--max-anomaly-rows",
        min=1,
        help="Maximum combined anomalies retained after severity sorting.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing anomaly-detection stage outputs.",
    ),
) -> None:
    """Run residual, rolling-statistic, and pattern-break anomaly detection."""
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    report_path = reports_dir / "anomaly_detection_report.md"
    manifest_path = reports_dir / "anomaly_detection_manifest.json"
    anomalies_csv_path = tables_dir / "anomalies.csv"
    series_summary_path = tables_dir / "anomaly_summary_by_series.csv"
    method_summary_path = tables_dir / "anomaly_method_summary.csv"
    residual_summary_path = tables_dir / "residual_anomaly_summary.csv"
    rolling_summary_path = tables_dir / "rolling_anomaly_summary.csv"
    pattern_break_days_path = tables_dir / "pattern_break_days.csv"
    forecast_plot_path = figures_dir / "anomaly_forecast_examples.png"
    daily_plot_path = figures_dir / "anomaly_daily_pattern_breaks.png"

    output_paths = [
        report_path,
        manifest_path,
        anomalies_csv_path,
        series_summary_path,
        method_summary_path,
        residual_summary_path,
        rolling_summary_path,
        pattern_break_days_path,
        output_anomalies_path,
        forecast_plot_path,
        daily_plot_path,
    ]
    ensure_outputs_can_be_written(output_paths, overwrite=overwrite)

    parsed_horizons = parse_optional_int_values(horizons)
    parsed_models = parse_optional_string_values(models)
    parsed_series_groups = parse_optional_string_values(series_groups)

    logger.info("Reading prediction source: {}", prediction_source_path)
    loaded_predictions = read_prediction_table(prediction_source_path)
    predictions = filter_predictions(
        loaded_predictions,
        horizons=parsed_horizons,
        models=parsed_models,
        series_groups=parsed_series_groups,
        max_client_series=max_client_series,
    )
    logger.info("Scoring {} prediction rows", len(predictions))

    residual_anomalies = build_residual_anomalies(
        predictions,
        residual_z_threshold=residual_z_threshold,
        percentage_error_threshold=percentage_error_threshold,
    )
    rolling_anomalies = build_rolling_observed_anomalies(
        predictions,
        rolling_window_steps=rolling_window_steps,
        min_periods=rolling_min_periods,
        rolling_z_threshold=rolling_z_threshold,
        preferred_horizon_steps=preferred_observed_horizon_steps,
        preferred_model=preferred_observed_model,
    )
    pattern_break_anomalies = build_pattern_break_anomalies(
        predictions,
        daily_z_threshold=daily_z_threshold,
        trailing_days=daily_trailing_days,
        min_periods=daily_min_periods,
        preferred_horizon_steps=preferred_observed_horizon_steps,
        preferred_model=preferred_observed_model,
    )
    anomalies = combine_and_limit_anomalies(
        [residual_anomalies, rolling_anomalies, pattern_break_anomalies],
        max_rows=max_anomaly_rows,
    )

    method_summary = summarize_anomaly_methods(anomalies)
    series_summary = summarize_anomalies_by_series(anomalies)
    residual_summary = summarize_anomalies_by_series(residual_anomalies)
    rolling_summary = summarize_anomalies_by_series(rolling_anomalies)
    pattern_break_days = summarize_pattern_break_days(anomalies)

    outputs = {
        "anomaly_report": str(report_path),
        "anomaly_manifest": str(manifest_path),
        "anomalies_csv": str(anomalies_csv_path),
        "anomalies_parquet": str(output_anomalies_path),
        "series_summary": str(series_summary_path),
        "method_summary": str(method_summary_path),
        "residual_summary": str(residual_summary_path),
        "rolling_summary": str(rolling_summary_path),
        "pattern_break_days": str(pattern_break_days_path),
        "forecast_examples": str(forecast_plot_path),
        "daily_pattern_break_examples": str(daily_plot_path),
    }
    manifest = AnomalyDetectionManifest(
        stage="Anomaly Detection",
        inputs={"prediction_source": str(prediction_source_path)},
        parameters=AnomalyDetectionConfig(
            prediction_source_path=str(prediction_source_path),
            prediction_source_name=prediction_source_name,
            horizons=parsed_horizons,
            models=parsed_models,
            series_groups=parsed_series_groups,
            max_client_series=max_client_series,
            residual_z_threshold=residual_z_threshold,
            percentage_error_threshold=percentage_error_threshold,
            rolling_window_steps=rolling_window_steps,
            rolling_min_periods=rolling_min_periods,
            rolling_z_threshold=rolling_z_threshold,
            daily_z_threshold=daily_z_threshold,
            daily_trailing_days=daily_trailing_days,
            daily_min_periods=daily_min_periods,
            preferred_observed_horizon_steps=preferred_observed_horizon_steps,
            preferred_observed_model=preferred_observed_model,
            max_anomaly_rows=max_anomaly_rows,
        ),
        data={
            "prediction_rows_loaded": int(len(loaded_predictions)),
            "prediction_rows_scored": int(len(predictions)),
            "series_count": int(predictions["unique_id"].nunique()),
            "residual_anomaly_rows": int(len(residual_anomalies)),
            "rolling_anomaly_rows": int(len(rolling_anomalies)),
            "pattern_break_rows": int(len(pattern_break_anomalies)),
            "combined_anomaly_rows": int(len(anomalies)),
            "earliest_target": str(predictions["target_ds"].min()),
            "latest_target": str(predictions["target_ds"].max()),
        },
        outputs=outputs,
        notes=[
            ("Forecast residual anomalies use the chosen prediction source as the residual baseline."),
            "Rolling observed anomalies use trailing shifted history only.",
            "Daily pattern-break detection is retrospective and intended for candidate review.",
            "Candidate anomalies should be reviewed with calendar, weather, and domain context.",
        ],
    )

    write_table(anomalies, anomalies_csv_path)
    write_frame_by_suffix(anomalies, output_anomalies_path)
    write_table(series_summary, series_summary_path)
    write_table(method_summary, method_summary_path)
    write_table(residual_summary, residual_summary_path)
    write_table(rolling_summary, rolling_summary_path)
    write_table(pattern_break_days, pattern_break_days_path)
    plot_anomaly_forecast_examples(predictions, anomalies, forecast_plot_path)
    plot_daily_pattern_break_examples(anomalies, daily_plot_path)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_anomaly_detection_report(
            anomalies=anomalies,
            method_summary=method_summary,
            series_summary=series_summary,
            pattern_break_days=pattern_break_days,
            manifest=manifest,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote report: {}", report_path)
    write_manifest(manifest, manifest_path)

    console.print("\n[bold green]anomaly detection complete.[/bold green]")
    console.print(f"Report: [cyan]{report_path}[/cyan]")
    console.print(f"Anomalies: [cyan]{anomalies_csv_path}[/cyan]")
    console.print(f"Combined anomaly rows: [bold]{len(anomalies):,}[/bold]")


if __name__ == "__main__":
    app()
