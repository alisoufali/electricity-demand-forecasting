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

from electricity_forecasting.models.statistical import (
    SUPPORTED_STATISTICAL_MODELS,
    build_internal_baseline_comparison,
    calculate_statistical_metrics,
    calculate_statistical_metrics_by_series,
    load_panel_from_processed,
    make_internal_baseline_predictions,
    parse_comma_separated_values,
    parse_int_values,
    parse_order,
    predict_ets_holdout,
    predict_prophet_rolling_refit,
    predict_sarimax_rolling,
    resample_panel,
    resolve_statistical_evaluation_window,
    sample_prediction_rows,
    select_modeling_series,
)
from electricity_forecasting.plotting import plot_statistical_forecast_examples
from electricity_forecasting.schemas import StatisticalForecastConfig, StatisticalForecastManifest
from electricity_forecasting.splitting import ensure_outputs_can_be_written

app = typer.Typer(
    add_completion=False,
    help="Run selected-series classical statistical forecasting models.",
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


def write_manifest(manifest: StatisticalForecastManifest, path: Path) -> None:
    """Write a statistical-modeling stage manifest.

    Args:
        manifest: Validated manifest object.
        path: Output JSON path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Wrote manifest: {}", path)


def render_statistical_model_report(
    metrics: pd.DataFrame,
    metrics_by_series: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    training_summary: pd.DataFrame,
    manifest: StatisticalForecastManifest,
) -> str:
    """Render the statistical forecasting report.

    Args:
        metrics: Model metrics by series group/horizon/model.
        metrics_by_series: Model metrics by individual series.
        baseline_metrics: Internal sparse-baseline metrics.
        comparison: Statistical model versus sparse-baseline comparison.
        training_summary: Per-series training/fitting summary.
        manifest: statistical-modeling stage manifest.

    Returns:
        Markdown report text.
    """
    metrics_preview = metrics.sort_values(["series_group", "horizon_steps", "wape"]).head(40)
    series_preview = metrics_by_series.sort_values(["series_group", "unique_id", "horizon_steps", "wape"]).head(40)

    lines = [
        "# statistical-modeling stage Classical Statistical Forecasting Report",
        "",
        "## Purpose",
        "",
        (
            "This stage evaluates selected-series statistical forecasting models on a lower-"
            "frequency version of the smart-meter panel. The goal is not to replace the Stage "
            "7 LightGBM model; it is to demonstrate classical ARIMA/SARIMA-style and Prophet-"
            "style forecasting knowledge in a controlled, reproducible, leakage-safe way."
        ),
        "",
        "## Why this stage is selected-series only",
        "",
        (
            "ARIMA/SARIMA and Prophet are informative but computationally expensive on a "
            "15-minute, multi-client panel. This stage therefore models the aggregate series "
            "and a small ranked client subset, using sparse rolling forecast origins."
        ),
        "",
        "## Run configuration",
        "",
        f"- **Models**: {', '.join(manifest.parameters.models)}",
        f"- **Resample frequency**: {manifest.parameters.resample_frequency}",
        f"- **Resample aggregation**: {manifest.parameters.resample_aggregation}",
        f"- **Horizons**: {', '.join(str(item) for item in manifest.parameters.horizons)} steps",
        f"- **Evaluation days**: {manifest.parameters.evaluation_days}",
        f"- **Train window days**: {manifest.parameters.train_window_days}",
        f"- **Origin stride steps**: {manifest.parameters.origin_stride_steps}",
        f"- **Max client series**: {manifest.parameters.max_client_series}",
        f"- **SARIMAX order**: {manifest.parameters.sarimax_order}",
        f"- **SARIMAX seasonal order**: {manifest.parameters.sarimax_seasonal_order}",
        "",
        "## Leakage and validation contract",
        "",
        "- Statistical models are fit only on observations available before the forecast origin.",
        "- SARIMAX uses rolling state updates without refitting on future target values.",
        "- Prophet, when enabled, uses sparse rolling refits using history up to each origin.",
        "- Baseline comparisons are computed on the same sparse origin/target grid.",
        "- Metrics are not directly comparable to LightGBM results if the resampling frequency differs.",
        "",
        "## Model metrics",
        "",
        metrics_preview.to_markdown(index=False),
        "",
    ]

    if not comparison.empty:
        lines.extend(
            [
                "## Comparison against sparse classical baselines",
                "",
                comparison.sort_values(["series_group", "horizon_steps", "wape"]).head(40).to_markdown(index=False),
                "",
            ]
        )

    if not baseline_metrics.empty:
        lines.extend(
            [
                "## Sparse internal baseline metrics",
                "",
                baseline_metrics.sort_values(["series_group", "horizon_steps", "wape"])
                .head(40)
                .to_markdown(index=False),
                "",
            ]
        )

    lines.extend(
        [
            "## Per-series metric preview",
            "",
            series_preview.to_markdown(index=False),
            "",
            "## Training summary",
            "",
            training_summary.to_markdown(index=False) if not training_summary.empty else "No training rows.",
            "",
            "## Interpretation notes",
            "",
            (
                "1. Treat these models as a statistical-methodology track. LightGBM remains the "
                "main practical supervised model from LightGBM stage."
            ),
            (
                "2. Use WAPE as the primary percentage-style metric because some client series "
                "have zeros or near-zero values."
            ),
            (
                "3. If classical models underperform seasonal naive baselines, that is useful "
                "evidence that electricity load seasonality is already very strong."
            ),
            (
                "4. Prophet is optional and dependency-gated. If enabled, document runtime and "
                "any install constraints in the final project report."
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
    aggregate_path: Path = typer.Option(
        Path("data/processed/electricity_aggregate.parquet"),
        "--aggregate-path",
        help="Processed aggregate series Parquet path.",
    ),
    long_selected_path: Path = typer.Option(
        Path("data/processed/electricity_long_selected.parquet"),
        "--long-selected-path",
        help="Processed selected-client long-format Parquet path.",
    ),
    output_predictions_path: Path = typer.Option(
        Path("data/interim/statistical/statistical_predictions.parquet"),
        "--output-predictions-path",
        help="Full statistical-modeling stage prediction table Parquet output path.",
    ),
    reports_dir: Path = typer.Option(
        Path("reports"),
        "--reports-dir",
        help="Reports directory for statistical-modeling stage outputs.",
    ),
    models: str = typer.Option(
        "sarimax,ets",
        "--models",
        help="Comma-separated models to run: sarimax,ets,prophet.",
    ),
    resample_frequency: str = typer.Option(
        "1h",
        "--resample-frequency",
        help="Pandas resampling frequency. Default is hourly for classical-model feasibility.",
    ),
    resample_aggregation: str = typer.Option(
        "mean",
        "--resample-aggregation",
        help="Resampling aggregation for load values: mean or sum.",
    ),
    horizons: str = typer.Option(
        "1,24,168",
        "--horizons",
        help="Comma-separated forecast horizons measured in resampled steps.",
    ),
    evaluation_days: int = typer.Option(
        30,
        "--evaluation-days",
        min=1,
        help="Number of final days used for evaluation when explicit dates are omitted.",
    ),
    evaluation_start: str | None = typer.Option(
        None,
        "--evaluation-start",
        help="Optional explicit evaluation start timestamp.",
    ),
    evaluation_end: str | None = typer.Option(
        None,
        "--evaluation-end",
        help="Optional explicit evaluation end timestamp.",
    ),
    train_window_days: int = typer.Option(
        180,
        "--train-window-days",
        min=14,
        help="Recent days before each evaluation origin retained for classical fitting.",
    ),
    origin_stride_steps: int = typer.Option(
        24,
        "--origin-stride-steps",
        min=1,
        help="Number of resampled steps between evaluated rolling origins.",
    ),
    max_client_series: int = typer.Option(
        3,
        "--max-client-series",
        min=0,
        help="Maximum selected client series to model. Use 0 for aggregate-only.",
    ),
    include_aggregate: bool = typer.Option(
        True,
        "--include-aggregate/--no-aggregate",
        help="Include aggregate_total in the selected statistical modeling panel.",
    ),
    sarimax_order: str = typer.Option(
        "1,0,0",
        "--sarimax-order",
        help="SARIMAX non-seasonal order p,d,q.",
    ),
    sarimax_seasonal_order: str = typer.Option(
        "1,0,0,24",
        "--sarimax-seasonal-order",
        help="SARIMAX seasonal order P,D,Q,s. Default s=24 for hourly daily seasonality.",
    ),
    ets_seasonal_periods: int = typer.Option(
        24,
        "--ets-seasonal-periods",
        min=2,
        help="ETS seasonal period in resampled steps.",
    ),
    prophet_daily_seasonality: bool = typer.Option(
        True,
        "--prophet-daily-seasonality/--no-prophet-daily-seasonality",
        help="Enable Prophet daily seasonality when Prophet is requested.",
    ),
    prophet_weekly_seasonality: bool = typer.Option(
        True,
        "--prophet-weekly-seasonality/--no-prophet-weekly-seasonality",
        help="Enable Prophet weekly seasonality when Prophet is requested.",
    ),
    max_prediction_sample_rows: int = typer.Option(
        10000,
        "--max-prediction-sample-rows",
        min=1,
        help="Maximum rows written to CSV prediction sample.",
    ),
    random_state: int = typer.Option(
        42,
        "--random-state",
        help="Random seed used for deterministic samples.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing statistical-modeling stage artifacts.",
    ),
) -> None:
    """Run selected-series classical forecasting models."""
    table_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    model_metrics_path = table_dir / "statistical_model_metrics.csv"
    metrics_by_series_path = table_dir / "statistical_model_metrics_by_series.csv"
    baseline_metrics_path = table_dir / "statistical_internal_baseline_metrics.csv"
    comparison_path = table_dir / "statistical_baseline_comparison.csv"
    predictions_sample_path = table_dir / "statistical_model_predictions.csv"
    training_summary_path = table_dir / "statistical_training_summary.csv"
    report_path = reports_dir / "statistical_model_report.md"
    manifest_path = reports_dir / "statistical_model_manifest.json"
    figure_path = figures_dir / "statistical_forecast_examples.png"

    output_paths = [
        output_predictions_path,
        model_metrics_path,
        metrics_by_series_path,
        baseline_metrics_path,
        comparison_path,
        predictions_sample_path,
        training_summary_path,
        report_path,
        manifest_path,
        figure_path,
    ]
    ensure_outputs_can_be_written(output_paths, overwrite=overwrite)

    selected_models = parse_comma_separated_values(models, "models")
    unsupported_models = sorted(set(selected_models) - SUPPORTED_STATISTICAL_MODELS)
    if unsupported_models:
        raise ValueError(f"Unsupported models requested: {unsupported_models}")
    horizon_values = parse_int_values(horizons, "horizons")
    order = parse_order(sarimax_order, expected_length=3, option_name="sarimax_order")
    seasonal_order = parse_order(
        sarimax_seasonal_order,
        expected_length=4,
        option_name="sarimax_seasonal_order",
    )

    frequency = pd.Timedelta(resample_frequency)
    if frequency <= pd.Timedelta(0):
        raise ValueError("resample_frequency must resolve to a positive duration")
    frequency_minutes = int(frequency / pd.Timedelta(minutes=1))
    if frequency_minutes < 1:
        raise ValueError("resample_frequency must be at least one minute")
    daily_period_steps = max(1, int(pd.Timedelta(days=1) / frequency))
    weekly_period_steps = max(1, int(pd.Timedelta(days=7) / frequency))

    logger.info("Loading processed panel data")
    panel = load_panel_from_processed(
        aggregate_path=aggregate_path,
        long_selected_path=long_selected_path,
        include_aggregate=include_aggregate,
        max_client_series=max(0, max_client_series),
    )
    resampled_panel = resample_panel(
        panel,
        frequency=resample_frequency,
        aggregation=resample_aggregation,
    )
    selected_panel = select_modeling_series(
        resampled_panel,
        include_aggregate=include_aggregate,
        max_client_series=max_client_series,
    )
    eval_start, eval_end = resolve_statistical_evaluation_window(
        selected_panel,
        evaluation_days=evaluation_days,
        evaluation_start=pd.Timestamp(evaluation_start) if evaluation_start else None,
        evaluation_end=pd.Timestamp(evaluation_end) if evaluation_end else None,
    )
    logger.info("Evaluation window: {} -> {}", eval_start, eval_end)
    logger.info(
        "Selected series: {}",
        ", ".join(sorted(str(item) for item in selected_panel["unique_id"].unique())),
    )

    prediction_frames: list[pd.DataFrame] = []
    training_rows: list[dict[str, object]] = []
    for (unique_id, series_group), series_data in selected_panel.groupby(["unique_id", "series_group"], observed=True):
        logger.info("Running statistical models for {} ({})", unique_id, series_group)
        if "sarimax" in selected_models:
            try:
                predictions, summary = predict_sarimax_rolling(
                    series_data=series_data,
                    horizons=horizon_values,
                    evaluation_start=eval_start,
                    evaluation_end=eval_end,
                    origin_stride_steps=origin_stride_steps,
                    frequency=frequency,
                    train_window_days=train_window_days,
                    order=order,
                    seasonal_order=seasonal_order,
                )
                prediction_frames.append(predictions)
                training_rows.append(summary)
            except ValueError as exc:
                logger.warning("Skipping SARIMAX for {}: {}", unique_id, exc)

        if "ets" in selected_models:
            try:
                predictions, summary = predict_ets_holdout(
                    series_data=series_data,
                    horizons=horizon_values,
                    evaluation_start=eval_start,
                    evaluation_end=eval_end,
                    origin_stride_steps=origin_stride_steps,
                    frequency=frequency,
                    train_window_days=train_window_days,
                    seasonal_periods=ets_seasonal_periods,
                )
                prediction_frames.append(predictions)
                training_rows.append(summary)
            except ValueError as exc:
                logger.warning("Skipping ETS for {}: {}", unique_id, exc)

        if "prophet" in selected_models:
            predictions, summary = predict_prophet_rolling_refit(
                series_data=series_data,
                horizons=horizon_values,
                evaluation_start=eval_start,
                evaluation_end=eval_end,
                origin_stride_steps=origin_stride_steps,
                frequency=frequency,
                train_window_days=train_window_days,
                daily_seasonality=prophet_daily_seasonality,
                weekly_seasonality=prophet_weekly_seasonality,
            )
            prediction_frames.append(predictions)
            training_rows.append(summary)

    if not prediction_frames:
        raise ValueError("No statistical predictions were generated")
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions = predictions.sort_values(
        ["series_group", "unique_id", "model", "horizon_steps", "origin_ds", "target_ds"]
    ).reset_index(drop=True)

    baseline_predictions = make_internal_baseline_predictions(
        selected_panel,
        horizons=horizon_values,
        evaluation_start=eval_start,
        evaluation_end=eval_end,
        origin_stride_steps=origin_stride_steps,
        frequency=frequency,
        daily_period_steps=daily_period_steps,
        weekly_period_steps=weekly_period_steps,
    )

    metrics = calculate_statistical_metrics(predictions)
    metrics_by_series = calculate_statistical_metrics_by_series(predictions)
    internal_baseline_metrics = pd.DataFrame()
    comparison = pd.DataFrame()
    if not baseline_predictions.empty:
        internal_baseline_metrics = calculate_statistical_metrics(baseline_predictions)
        comparison = build_internal_baseline_comparison(metrics, internal_baseline_metrics)
    training_summary = pd.DataFrame(training_rows)

    output_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_predictions_path, index=False)
    logger.info("Wrote full statistical predictions: {}", output_predictions_path)

    write_table(metrics, model_metrics_path)
    write_table(metrics_by_series, metrics_by_series_path)
    write_table(internal_baseline_metrics, baseline_metrics_path)
    write_table(comparison, comparison_path)
    write_table(
        sample_prediction_rows(predictions, max_rows=max_prediction_sample_rows, random_state=random_state),
        predictions_sample_path,
    )
    write_table(training_summary, training_summary_path)
    plot_statistical_forecast_examples(predictions, figure_path)

    manifest = StatisticalForecastManifest(
        stage="Classical Statistical Forecasting",
        inputs={
            "aggregate": str(aggregate_path.resolve()),
            "long_selected": str(long_selected_path.resolve()),
        },
        parameters=StatisticalForecastConfig(
            models=selected_models,
            resample_frequency=resample_frequency,
            resample_aggregation=resample_aggregation,
            horizons=horizon_values,
            evaluation_days=evaluation_days,
            evaluation_start=str(eval_start),
            evaluation_end=str(eval_end),
            train_window_days=train_window_days,
            origin_stride_steps=origin_stride_steps,
            max_client_series=max_client_series,
            include_aggregate=include_aggregate,
            sarimax_order=list(order),
            sarimax_seasonal_order=list(seasonal_order),
            ets_seasonal_periods=ets_seasonal_periods,
            prophet_daily_seasonality=prophet_daily_seasonality,
            prophet_weekly_seasonality=prophet_weekly_seasonality,
            random_state=random_state,
        ),
        data={
            "input_panel_rows": int(len(panel)),
            "resampled_panel_rows": int(len(resampled_panel)),
            "selected_panel_rows": int(len(selected_panel)),
            "selected_series_count": int(selected_panel["unique_id"].nunique()),
            "prediction_rows": int(len(predictions)),
            "baseline_prediction_rows": int(len(baseline_predictions)),
            "frequency_minutes": frequency_minutes,
        },
        outputs={
            "statistical_report": str(report_path.resolve()),
            "statistical_manifest": str(manifest_path.resolve()),
            "statistical_metrics": str(model_metrics_path.resolve()),
            "statistical_metrics_by_series": str(metrics_by_series_path.resolve()),
            "statistical_internal_baseline_metrics": str(baseline_metrics_path.resolve()),
            "statistical_baseline_comparison": str(comparison_path.resolve()),
            "statistical_training_summary": str(training_summary_path.resolve()),
            "statistical_model_predictions": str(predictions_sample_path.resolve()),
            "statistical_predictions_parquet": str(output_predictions_path.resolve()),
            "statistical_forecast_examples": str(figure_path.resolve()),
        },
        notes=[
            "Classical models are evaluated on selected series only to keep runtime reasonable.",
            "Default resampling is hourly, so metrics are not directly comparable to 15-minute ML metrics.",
            "Prophet is implemented as an optional model and requires `uv add prophet` before use.",
        ],
    )

    report_text = render_statistical_model_report(
        metrics=metrics,
        metrics_by_series=metrics_by_series,
        baseline_metrics=internal_baseline_metrics,
        comparison=comparison,
        training_summary=training_summary,
        manifest=manifest,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    logger.info("Wrote report: {}", report_path)
    write_manifest(manifest, manifest_path)

    console.print("\n[bold green]statistical forecasting complete.[/bold green]")
    console.print(f"Report: [cyan]{report_path}[/cyan]")
    console.print(f"Metrics: [cyan]{model_metrics_path}[/cyan]")
    console.print(f"Predictions: [cyan]{output_predictions_path}[/cyan]")


if __name__ == "__main__":
    app()
