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

from electricity_forecasting.metrics import summarize_metrics_by_group
from electricity_forecasting.models.baseline import (
    build_best_model_table,
    make_baseline_predictions,
    parse_horizons,
    prepare_panel_data,
    render_baseline_report,
    sample_predictions,
)
from electricity_forecasting.plotting import plot_baseline_forecast_examples
from electricity_forecasting.splitting import (
    DEFAULT_EVALUATION_DAYS,
    ensure_outputs_can_be_written,
    parse_optional_timestamp,
    resolve_evaluation_window,
)

console = Console()
app = typer.Typer(add_completion=False, help="Run baseline forecasting artifacts.")

DEFAULT_AGGREGATE_PATH = Path("data/processed/electricity_aggregate.parquet")
DEFAULT_LONG_SELECTED_PATH = Path("data/processed/electricity_long_selected.parquet")
DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_INTERIM_DIR = Path("data/interim/baselines")
DEFAULT_HORIZONS = "4,96,672"


def write_table(data: pd.DataFrame, path: Path) -> Path:
    """Write a CSV table, creating parent directories first.

    Args:
        data: DataFrame to write.
        path: Destination CSV path.

    Returns:
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    logger.info("Wrote table: {}", path)
    return path


def write_json(data: dict[str, object], path: Path) -> Path:
    """Write a JSON object, creating parent directories first.

    Args:
        data: JSON-serializable dictionary.
        path: Destination JSON path.

    Returns:
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Wrote JSON: {}", path)
    return path


@app.command()
def main(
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
            help="Directory where baseline reports, tables, and figures will be written.",
        ),
    ] = DEFAULT_REPORTS_DIR,
    interim_dir: Annotated[
        Path,
        typer.Option(
            "--interim-dir",
            help="Directory where full baseline prediction artifacts will be written.",
        ),
    ] = DEFAULT_INTERIM_DIR,
    horizons: Annotated[
        str,
        typer.Option(
            "--horizons",
            help="Comma-separated forecast horizons in 15-minute steps.",
        ),
    ] = DEFAULT_HORIZONS,
    evaluation_days: Annotated[
        int,
        typer.Option(
            "--evaluation-days",
            min=1,
            help="Number of final complete days used as the target evaluation window.",
        ),
    ] = DEFAULT_EVALUATION_DAYS,
    evaluation_start: Annotated[
        str | None,
        typer.Option(
            "--evaluation-start",
            help="Optional explicit target evaluation start timestamp.",
        ),
    ] = None,
    evaluation_end: Annotated[
        str | None,
        typer.Option(
            "--evaluation-end",
            help="Optional explicit target evaluation end timestamp.",
        ),
    ] = None,
    max_client_series: Annotated[
        int | None,
        typer.Option(
            "--max-client-series",
            min=1,
            help="Optional number of highest-load selected client series to evaluate.",
        ),
    ] = None,
    include_aggregate: Annotated[
        bool,
        typer.Option(
            "--include-aggregate/--no-include-aggregate",
            help="Include the aggregate_total series in the baseline benchmark.",
        ),
    ] = True,
    prediction_sample_rows: Annotated[
        int,
        typer.Option(
            "--prediction-sample-rows",
            min=1,
            help="Rows to keep per series/horizon/model in the CSV prediction sample.",
        ),
    ] = 50,
    plot_series: Annotated[
        str,
        typer.Option(
            "--plot-series",
            help="Series ID used for the forecast example plot.",
        ),
    ] = "aggregate_total",
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite existing baseline outputs."),
    ] = False,
) -> None:
    """Run leakage-safe baseline forecasting and write baseline artifacts."""
    parsed_horizons = parse_horizons(horizons)
    reports_dir = reports_dir.resolve()
    interim_dir = interim_dir.resolve()
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"

    output_paths = {
        "baseline_report": reports_dir / "baseline_model_report.md",
        "baseline_manifest": reports_dir / "baseline_manifest.json",
        "baseline_metrics": tables_dir / "baseline_metrics.csv",
        "baseline_metrics_by_series": tables_dir / "baseline_metrics_by_series.csv",
        "baseline_best_models": tables_dir / "baseline_best_models.csv",
        "baseline_predictions_sample": tables_dir / "baseline_predictions_sample.csv",
        "baseline_predictions_parquet": interim_dir / "baseline_predictions.parquet",
        "baseline_forecast_examples": figures_dir / "baseline_forecast_examples.png",
    }
    ensure_outputs_can_be_written(list(output_paths.values()), overwrite=overwrite)

    logger.info("Reading aggregate data: {}", aggregate_path)
    aggregate_data = pd.read_parquet(aggregate_path)
    logger.info("Reading selected long data: {}", long_selected_path)
    long_selected_data = pd.read_parquet(long_selected_path)

    panel_data = prepare_panel_data(
        aggregate_data=aggregate_data,
        long_selected_data=long_selected_data,
        include_aggregate=include_aggregate,
        max_client_series=max_client_series,
    )
    logger.info(
        "Prepared panel with {} rows and {} series",
        len(panel_data),
        panel_data["unique_id"].nunique(),
    )

    start, end, excluded_partial_final_day = resolve_evaluation_window(
        panel_data["ds"],
        evaluation_days=evaluation_days,
        evaluation_start=parse_optional_timestamp(evaluation_start),
        evaluation_end=parse_optional_timestamp(evaluation_end),
    )
    logger.info("Evaluation target window: {} to {}", start, end)

    predictions = make_baseline_predictions(
        panel_data=panel_data,
        horizons=parsed_horizons,
        evaluation_start=start,
        evaluation_end=end,
    )
    logger.info("Generated {} baseline prediction rows", len(predictions))

    metrics = summarize_metrics_by_group(
        predictions,
        group_columns=["series_group", "horizon_steps", "horizon_label", "model"],
    )
    metrics_by_series = summarize_metrics_by_group(
        predictions,
        group_columns=[
            "series_group",
            "unique_id",
            "horizon_steps",
            "horizon_label",
            "model",
        ],
    )
    best_models = build_best_model_table(metrics)
    prediction_sample = sample_predictions(
        predictions,
        max_rows_per_group=prediction_sample_rows,
    )

    output_paths["baseline_predictions_parquet"].parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_paths["baseline_predictions_parquet"], index=False)
    logger.info("Wrote full predictions: {}", output_paths["baseline_predictions_parquet"])

    write_table(metrics, output_paths["baseline_metrics"])
    write_table(metrics_by_series, output_paths["baseline_metrics_by_series"])
    write_table(best_models, output_paths["baseline_best_models"])
    write_table(prediction_sample, output_paths["baseline_predictions_sample"])

    try:
        plot_baseline_forecast_examples(
            predictions=predictions,
            output_path=output_paths["baseline_forecast_examples"],
            unique_id=plot_series,
        )
    except ValueError as exc:
        logger.warning("Could not create baseline example plot for {}: {}", plot_series, exc)

    manifest = {
        "stage": "Baseline Forecasting",
        "inputs": {
            "aggregate_path": str(aggregate_path),
            "long_selected_path": str(long_selected_path),
        },
        "parameters": {
            "horizons": parsed_horizons,
            "evaluation_days": evaluation_days,
            "evaluation_start_argument": evaluation_start,
            "evaluation_end_argument": evaluation_end,
            "include_aggregate": include_aggregate,
            "max_client_series": max_client_series,
            "prediction_sample_rows": prediction_sample_rows,
            "plot_series": plot_series,
        },
        "evaluation_window": {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "excluded_partial_final_day": excluded_partial_final_day,
        },
        "data": {
            "series_count": int(panel_data["unique_id"].nunique()),
            "panel_rows": int(len(panel_data)),
            "prediction_rows": int(len(predictions)),
            "target_rows": int(predictions[["unique_id", "horizon_steps", "target_ds"]].drop_duplicates().shape[0]),
        },
        "outputs": {name: str(path) for name, path in output_paths.items()},
    }

    report = render_baseline_report(
        aggregate_metrics=metrics,
        best_models=best_models,
        manifest=manifest,
    )
    output_paths["baseline_report"].parent.mkdir(parents=True, exist_ok=True)
    output_paths["baseline_report"].write_text(report, encoding="utf-8")
    logger.info("Wrote report: {}", output_paths["baseline_report"])
    write_json(manifest, output_paths["baseline_manifest"])

    console.print("\n[bold green]baseline forecasting complete.[/bold green]")
    console.print(f"Report: [cyan]{output_paths['baseline_report']}[/cyan]")
    console.print(f"Metrics: [cyan]{output_paths['baseline_metrics']}[/cyan]")


if __name__ == "__main__":
    app()
