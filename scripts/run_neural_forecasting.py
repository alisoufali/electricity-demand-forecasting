# ruff: noqa: B008,E402,I001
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

from electricity_forecasting.models.neural import (
    build_neural_baseline_comparison,
    calculate_neural_metrics,
    calculate_neural_metrics_by_series,
    choose_input_size,
    filter_series_with_sufficient_history,
    frequency_to_minutes,
    load_neural_panel,
    make_same_grid_baseline_predictions,
    parse_comma_separated_values,
    parse_int_values,
    run_neural_cross_validation,
    sample_prediction_rows,
    standardize_neural_predictions,
    validate_neural_accelerator,
    validate_neural_models,
)
from electricity_forecasting.plotting import plot_neural_forecast_examples
from electricity_forecasting.schemas import NeuralForecastConfig, NeuralForecastManifest
from electricity_forecasting.splitting import ensure_outputs_can_be_written

app = typer.Typer(
    add_completion=False,
    help="Run lightweight NeuralForecast experiments.",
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


def write_manifest(manifest: NeuralForecastManifest, path: Path) -> None:
    """Write a neural-forecasting stage manifest.

    Args:
        manifest: Validated manifest object.
        path: Output JSON path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Wrote manifest: {}", path)


def render_neural_model_report(
    metrics: pd.DataFrame,
    metrics_by_series: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    training_summary: pd.DataFrame,
    manifest: NeuralForecastManifest,
) -> str:
    """Render the neural forecasting report.

    Args:
        metrics: Neural model metrics by series group/horizon/model.
        metrics_by_series: Neural model metrics by individual series.
        baseline_metrics: Same-grid internal baseline metrics.
        comparison: Neural model versus same-grid baseline comparison.
        training_summary: Per-horizon neural training summary.
        manifest: neural-forecasting stage manifest.

    Returns:
        Markdown report text.
    """
    metrics_preview = metrics.sort_values(["series_group", "horizon_steps", "wape"]).head(40)
    series_preview = metrics_by_series.sort_values(["series_group", "unique_id", "horizon_steps", "wape"]).head(40)

    lines = [
        "# neural-forecasting stage Neural Forecasting Report",
        "",
        "## Purpose",
        "",
        (
            "This stage adds a lightweight NeuralForecast track to demonstrate modern "
            "deep-learning time-series modeling. It is intentionally selected-series and "
            "hourly-resampled so neural dependencies and runtime do not block the portfolio."
        ),
        "",
        "## Why this stage is lightweight",
        "",
        (
            "The project already has strong leakage-safe baselines and LightGBM models on the "
            "15-minute feature matrix. Neural models are included to demonstrate exposure to "
            "NHITS/N-BEATS-style models, not to force a full production neural system."
        ),
        "",
        "## Run configuration",
        "",
        f"- **Models**: {', '.join(manifest.parameters.models)}",
        f"- **Resample frequency**: {manifest.parameters.resample_frequency}",
        f"- **Resample aggregation**: {manifest.parameters.resample_aggregation}",
        f"- **Horizons**: {', '.join(str(item) for item in manifest.parameters.horizons)} steps",
        f"- **Cross-validation windows**: {manifest.parameters.n_windows}",
        f"- **Origin stride steps**: {manifest.parameters.origin_stride_steps}",
        f"- **History days retained**: {manifest.parameters.history_days}",
        f"- **Max client series**: {manifest.parameters.max_client_series}",
        f"- **Max training steps**: {manifest.parameters.max_steps}",
        f"- **Batch size**: {manifest.parameters.batch_size}",
        f"- **Windows batch size**: {manifest.parameters.windows_batch_size}",
        "",
        "## Leakage and validation contract",
        "",
        "- Each neural cross-validation target is after its cutoff/origin timestamp.",
        "- Neural models receive only historical observations before the forecast cutoff.",
        "- Same-grid naive baselines are computed on the exact neural prediction grid.",
        "- Metrics are not directly comparable to LightGBM results if The neural workflow uses hourly resampling.",
        "- WAPE is emphasized because selected-client series can include zeros or near-zero values.",
        "",
        "## Neural model metrics",
        "",
        metrics_preview.to_markdown(index=False),
        "",
    ]

    if not comparison.empty:
        lines.extend(
            [
                "## Comparison against same-grid baselines",
                "",
                comparison.sort_values(["series_group", "horizon_steps", "neural_wape"])
                .head(40)
                .to_markdown(index=False),
                "",
            ]
        )

    if not baseline_metrics.empty:
        lines.extend(
            [
                "## Same-grid baseline metrics",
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
                "1. Treat this as a deep-learning demonstration track. LightGBM remains the "
                "main practical high-frequency model unless neural results clearly justify more work."
            ),
            (
                "2. If neural models underperform seasonal baselines, report it honestly; neural "
                "models often need more tuning, covariates, and runtime budget."
            ),
            (
                "3. The hourly resampling choice keeps the experiment robust and affordable, but "
                "it changes the exact metric scale compared with native 15-minute models."
            ),
            (
                "4. Future improvements could add calendar covariates, weather, holidays, and "
                "larger training budgets before considering a production neural model."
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
def main(  # noqa: PLR0913,PLR0915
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
        Path("data/interim/neural/neural_predictions.parquet"),
        "--output-predictions-path",
        help="Full neural prediction table Parquet output path.",
    ),
    reports_dir: Path = typer.Option(
        Path("reports"),
        "--reports-dir",
        help="Reports directory for neural-forecasting stage outputs.",
    ),
    models: str = typer.Option(
        "nhits",
        "--models",
        help="Comma-separated neural models to run: nhits,nbeats.",
    ),
    resample_frequency: str = typer.Option(
        "1h",
        "--resample-frequency",
        help="Pandas resampling frequency. Hourly is the recommended lightweight default.",
    ),
    resample_aggregation: str = typer.Option(
        "mean",
        "--resample-aggregation",
        help="Resampling aggregation: mean or sum.",
    ),
    horizons: str = typer.Option(
        "1,24,168",
        "--horizons",
        help="Comma-separated horizons measured in resampled time steps.",
    ),
    max_client_series: int = typer.Option(
        3,
        "--max-client-series",
        min=0,
        help="Maximum selected-client series to train neural models on.",
    ),
    include_aggregate: bool = typer.Option(
        True,
        "--include-aggregate/--exclude-aggregate",
        help="Include aggregate_total in neural experiments.",
    ),
    history_days: int | None = typer.Option(
        240,
        "--history-days",
        min=1,
        help="Optional final history window retained after resampling. Use None to keep all history.",
    ),
    n_windows: int = typer.Option(
        3,
        "--n-windows",
        min=1,
        help="Number of sparse NeuralForecast cross-validation windows.",
    ),
    origin_stride_steps: int = typer.Option(
        24,
        "--origin-stride-steps",
        min=1,
        help="Step size between neural cross-validation cutoffs.",
    ),
    val_size: int = typer.Option(
        0,
        "--val-size",
        min=0,
        help="Validation size passed to NeuralForecast cross-validation.",
    ),
    input_size_multiplier: int = typer.Option(
        2,
        "--input-size-multiplier",
        min=1,
        help="Input window multiplier applied to each horizon.",
    ),
    min_input_size: int = typer.Option(
        24,
        "--min-input-size",
        min=1,
        help="Minimum neural input window size.",
    ),
    max_input_size: int = typer.Option(
        336,
        "--max-input-size",
        min=1,
        help="Maximum neural input window size.",
    ),
    max_steps: int = typer.Option(
        150,
        "--max-steps",
        min=1,
        help="Maximum training steps per neural model.",
    ),
    learning_rate: float = typer.Option(
        0.001,
        "--learning-rate",
        min=0.0,
        help="Neural optimizer learning rate.",
    ),
    batch_size: int = typer.Option(
        32,
        "--batch-size",
        min=1,
        help="NeuralForecast batch size.",
    ),
    windows_batch_size: int = typer.Option(
        256,
        "--windows-batch-size",
        min=1,
        help="NeuralForecast windows batch size.",
    ),
    accelerator: str = typer.Option(
        "cpu",
        "--accelerator",
        help="NeuralForecast/PyTorch Lightning accelerator: cpu, auto, or gpu. CPU is the safe default.",
    ),
    devices: int = typer.Option(
        1,
        "--devices",
        min=1,
        help="Number of devices passed to NeuralForecast/PyTorch Lightning.",
    ),
    random_state: int = typer.Option(
        42,
        "--random-state",
        help="Random seed.",
    ),
    max_prediction_sample_rows_per_group: int = typer.Option(
        50,
        "--max-prediction-sample-rows-per-group",
        min=1,
        help="Maximum prediction sample rows per series/horizon/model.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing neural-forecasting stage outputs.",
    ),
) -> None:
    """Run a lightweight selected-series NeuralForecast experiment."""
    reports_tables_dir = reports_dir / "tables"
    reports_figures_dir = reports_dir / "figures"
    metrics_path = reports_tables_dir / "neural_model_metrics.csv"
    metrics_by_series_path = reports_tables_dir / "neural_model_metrics_by_series.csv"
    baseline_metrics_path = reports_tables_dir / "neural_internal_baseline_metrics.csv"
    comparison_path = reports_tables_dir / "neural_baseline_comparison.csv"
    training_summary_path = reports_tables_dir / "neural_training_summary.csv"
    predictions_sample_path = reports_tables_dir / "neural_model_predictions.csv"
    figure_path = reports_figures_dir / "neural_forecast_examples.png"
    report_path = reports_dir / "neural_model_report.md"
    manifest_path = reports_dir / "neural_model_manifest.json"

    output_paths = [
        output_predictions_path,
        metrics_path,
        metrics_by_series_path,
        baseline_metrics_path,
        comparison_path,
        training_summary_path,
        predictions_sample_path,
        figure_path,
        report_path,
        manifest_path,
    ]
    ensure_outputs_can_be_written(output_paths, overwrite=overwrite)

    parsed_models = validate_neural_models(parse_comma_separated_values(models, "--models"))
    parsed_accelerator = validate_neural_accelerator(accelerator)
    parsed_horizons = parse_int_values(horizons, "--horizons")
    frequency_minutes = frequency_to_minutes(resample_frequency)

    logger.info("Loading and resampling selected neural panel")
    panel = load_neural_panel(
        aggregate_path=aggregate_path,
        long_selected_path=long_selected_path,
        include_aggregate=include_aggregate,
        max_client_series=max_client_series,
        resample_frequency=resample_frequency,
        resample_aggregation=resample_aggregation,
        history_days=history_days,
    )
    max_required_input_size = max(
        choose_input_size(
            horizon_steps=horizon,
            input_size_multiplier=input_size_multiplier,
            min_input_size=min_input_size,
            max_input_size=max_input_size,
        )
        for horizon in parsed_horizons
    )
    panel = filter_series_with_sufficient_history(
        panel=panel,
        horizons=parsed_horizons,
        n_windows=n_windows,
        origin_stride_steps=origin_stride_steps,
        input_size=max_required_input_size,
        val_size=val_size,
    )
    series_group_map = dict(
        panel[["unique_id", "series_group"]]
        .drop_duplicates()
        .assign(unique_id=lambda data: data["unique_id"].astype(str))
        .values
    )
    neural_data = panel[["unique_id", "ds", "y"]].copy()
    neural_data["unique_id"] = neural_data["unique_id"].astype(str)

    prediction_frames: list[pd.DataFrame] = []
    training_rows: list[dict[str, object]] = []
    for horizon in parsed_horizons:
        input_size = choose_input_size(
            horizon_steps=horizon,
            input_size_multiplier=input_size_multiplier,
            min_input_size=min_input_size,
            max_input_size=max_input_size,
        )
        logger.info(
            "Running NeuralForecast models={} horizon={} input_size={}",
            parsed_models,
            horizon,
            input_size,
        )
        raw_predictions = run_neural_cross_validation(
            neural_data=neural_data,
            model_names=parsed_models,
            horizon_steps=horizon,
            input_size=input_size,
            max_steps=max_steps,
            learning_rate=learning_rate,
            batch_size=batch_size,
            windows_batch_size=windows_batch_size,
            val_size=val_size,
            n_windows=n_windows,
            origin_stride_steps=origin_stride_steps,
            random_state=random_state,
            frequency=resample_frequency,
            accelerator=parsed_accelerator,
            devices=devices,
        )
        standardized = standardize_neural_predictions(
            raw_predictions=raw_predictions,
            horizon_steps=horizon,
            frequency_minutes=frequency_minutes,
            series_group_map=series_group_map,
        )
        if not standardized.empty:
            prediction_frames.append(standardized)
        training_rows.append(
            {
                "horizon_steps": horizon,
                "horizon_label": standardized["horizon_label"].iloc[0] if not standardized.empty else "unknown",
                "models": ",".join(parsed_models),
                "input_size": input_size,
                "n_windows": n_windows,
                "origin_stride_steps": origin_stride_steps,
                "series_count": int(neural_data["unique_id"].nunique()),
                "training_rows_available": int(len(neural_data)),
                "prediction_rows": int(len(standardized)),
                "max_steps": max_steps,
                "accelerator": parsed_accelerator,
                "devices": devices,
            }
        )

    if not prediction_frames:
        raise ValueError("No neural predictions were generated")
    predictions = pd.concat(prediction_frames, ignore_index=True)
    prediction_grid = predictions[
        [
            "unique_id",
            "series_group",
            "origin_ds",
            "target_ds",
            "horizon_steps",
            "horizon_label",
            "y_true",
        ]
    ].drop_duplicates()
    baseline_predictions = make_same_grid_baseline_predictions(
        panel=panel,
        prediction_grid=prediction_grid,
    )

    metrics = calculate_neural_metrics(predictions)
    metrics_by_series = calculate_neural_metrics_by_series(predictions)
    baseline_metrics = (
        calculate_neural_metrics(baseline_predictions) if not baseline_predictions.empty else pd.DataFrame()
    )
    comparison = build_neural_baseline_comparison(
        neural_metrics=metrics,
        baseline_metrics=baseline_metrics,
    )
    training_summary = pd.DataFrame(training_rows)
    predictions_sample = sample_prediction_rows(
        predictions=predictions,
        max_rows_per_group=max_prediction_sample_rows_per_group,
    )

    output_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_predictions_path, index=False)
    logger.info("Wrote full neural predictions: {}", output_predictions_path)

    write_table(metrics, metrics_path)
    write_table(metrics_by_series, metrics_by_series_path)
    write_table(baseline_metrics, baseline_metrics_path)
    write_table(comparison, comparison_path)
    write_table(training_summary, training_summary_path)
    write_table(predictions_sample, predictions_sample_path)

    reports_figures_dir.mkdir(parents=True, exist_ok=True)
    plot_neural_forecast_examples(predictions, figure_path)
    logger.info("Wrote neural forecast figure: {}", figure_path)

    manifest = NeuralForecastManifest(
        stage="Neural Forecasting",
        inputs={
            "aggregate_path": str(aggregate_path),
            "long_selected_path": str(long_selected_path),
        },
        parameters=NeuralForecastConfig(
            models=parsed_models,
            resample_frequency=resample_frequency,
            resample_aggregation=resample_aggregation,
            horizons=parsed_horizons,
            n_windows=n_windows,
            origin_stride_steps=origin_stride_steps,
            val_size=val_size,
            history_days=history_days,
            max_client_series=max_client_series,
            include_aggregate=include_aggregate,
            input_size_multiplier=input_size_multiplier,
            min_input_size=min_input_size,
            max_input_size=max_input_size,
            max_steps=max_steps,
            learning_rate=learning_rate,
            batch_size=batch_size,
            windows_batch_size=windows_batch_size,
            accelerator=parsed_accelerator,
            devices=devices,
            random_state=random_state,
        ),
        data={
            "panel_rows": int(len(panel)),
            "series_count": int(panel["unique_id"].nunique()),
            "series_group_count": int(panel["series_group"].nunique()),
            "prediction_rows": int(len(predictions)),
            "baseline_prediction_rows": int(len(baseline_predictions)),
            "frequency_minutes": int(frequency_minutes),
            "start_timestamp": str(panel["ds"].min()),
            "end_timestamp": str(panel["ds"].max()),
        },
        outputs={
            "full_predictions": str(output_predictions_path),
            "metrics": str(metrics_path),
            "metrics_by_series": str(metrics_by_series_path),
            "internal_baseline_metrics": str(baseline_metrics_path),
            "baseline_comparison": str(comparison_path),
            "training_summary": str(training_summary_path),
            "prediction_sample": str(predictions_sample_path),
            "forecast_examples": str(figure_path),
            "report": str(report_path),
            "manifest": str(manifest_path),
        },
        notes=[
            "The neural workflow uses hourly resampling by default to keep neural runtime manageable.",
            "Same-grid baselines are computed on the exact neural cross-validation target grid.",
            "This stage demonstrates neural forecasting exposure; LightGBM remains the primary practical model unless "
            " neural results justify more tuning."
            "The default accelerator is CPU to avoid PyTorch Lightning auto-selecting incompatible local CUDA "
            "hardware.",
        ],
    )
    write_manifest(manifest, manifest_path)

    report = render_neural_model_report(
        metrics=metrics,
        metrics_by_series=metrics_by_series,
        baseline_metrics=baseline_metrics,
        comparison=comparison,
        training_summary=training_summary,
        manifest=manifest,
    )
    report_path.write_text(report, encoding="utf-8")
    logger.info("Wrote report: {}", report_path)

    console.print("\n[bold green]neural forecasting complete.[/bold green]")
    console.print(f"Report: [cyan]{report_path}[/cyan]")
    console.print(f"Metrics: [cyan]{metrics_path}[/cyan]")
    console.print(f"Predictions: [cyan]{output_predictions_path}[/cyan]")


if __name__ == "__main__":
    app()
