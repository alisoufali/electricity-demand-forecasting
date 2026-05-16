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

from electricity_forecasting.features import (
    DEFAULT_FREQUENCY_MINUTES,
    build_feature_matrix,
    load_baseline_evaluation_window,
    parse_positive_int_list,
    prepare_feature_panel,
    render_feature_engineering_report,
    sample_feature_validation_rows,
)
from electricity_forecasting.schemas import FeatureBuildConfig, FeatureBuildManifest
from electricity_forecasting.splitting import (
    ensure_outputs_can_be_written,
    parse_optional_timestamp,
    resolve_evaluation_window,
)

console = Console()
app = typer.Typer(add_completion=False, help="Build feature-engineering stage leakage-safe ML feature matrix.")

DEFAULT_AGGREGATE_PATH = Path("data/processed/electricity_aggregate.parquet")
DEFAULT_LONG_SELECTED_PATH = Path("data/processed/electricity_long_selected.parquet")
DEFAULT_BASELINE_MANIFEST_PATH = Path("reports/baseline_manifest.json")
DEFAULT_BASELINE_BEST_MODELS_PATH = Path("reports/tables/baseline_best_models.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/feature_matrix.parquet")
DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_HORIZONS = "4,96,672"
DEFAULT_LAGS = "1,4,96,672"
DEFAULT_ROLLING_WINDOWS = "4,96,672"


def write_table(data: pd.DataFrame, path: Path) -> Path:
    """Write a CSV table and create parent directories.

    Args:
        data: DataFrame to write.
        path: Output CSV path.

    Returns:
        Written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    logger.info("Wrote table: {}", path)
    return path


def write_json(data: dict[str, object], path: Path) -> Path:
    """Write a JSON dictionary and create parent directories.

    Args:
        data: JSON-serializable dictionary.
        path: Output JSON path.

    Returns:
        Written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Wrote JSON: {}", path)
    return path


def resolve_feature_evaluation_window(
    panel_data: pd.DataFrame,
    baseline_manifest_path: Path,
    evaluation_start: str | None,
    evaluation_end: str | None,
    evaluation_days: int,
) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    """Resolve feature train/evaluation target split boundaries.

    Args:
        panel_data: Long panel used to infer fallback date ranges.
        baseline_manifest_path: Optional baseline manifest path.
        evaluation_start: Explicit CLI evaluation start timestamp.
        evaluation_end: Explicit CLI evaluation end timestamp.
        evaluation_days: Fallback final-day count when no manifest is available.

    Returns:
        Tuple of ``(start, end, source)``.
    """
    cli_start = parse_optional_timestamp(evaluation_start)
    cli_end = parse_optional_timestamp(evaluation_end)
    if cli_start is not None and cli_end is not None:
        return cli_start, cli_end, "cli"

    manifest_start, manifest_end = load_baseline_evaluation_window(baseline_manifest_path)
    start = cli_start if cli_start is not None else manifest_start
    end = cli_end if cli_end is not None else manifest_end
    if start is not None and end is not None:
        return start, end, "baseline_manifest"

    fallback_start, fallback_end, _ = resolve_evaluation_window(
        panel_data["ds"],
        evaluation_days=evaluation_days,
    )
    return fallback_start, fallback_end, "fallback_final_complete_days"


def read_optional_baseline_best_models(path: Path) -> pd.DataFrame | None:
    """Read best-baseline metrics if available.

    Args:
        path: CSV path for baseline best models.

    Returns:
        DataFrame or ``None`` when the file is absent.
    """
    if not path.exists():
        logger.warning("Baseline best-model table not found, skipping context: {}", path)
        return None
    return pd.read_csv(path)


@app.command()
def main(  # noqa: PLR0913 - Typer command exposes explicit stage options.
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
    output_path: Annotated[
        Path,
        typer.Option(
            "--output-path",
            help="Output Parquet path for the supervised feature matrix.",
        ),
    ] = DEFAULT_OUTPUT_PATH,
    reports_dir: Annotated[
        Path,
        typer.Option(
            "--reports-dir",
            help="Directory where feature-engineering stage reports and tables will be written.",
        ),
    ] = DEFAULT_REPORTS_DIR,
    baseline_manifest_path: Annotated[
        Path,
        typer.Option(
            "--baseline-manifest-path",
            help="baseline manifest used to inherit the evaluation window.",
        ),
    ] = DEFAULT_BASELINE_MANIFEST_PATH,
    baseline_best_models_path: Annotated[
        Path,
        typer.Option(
            "--baseline-best-models-path",
            help="baseline stage best baseline metrics table used in the feature report.",
        ),
    ] = DEFAULT_BASELINE_BEST_MODELS_PATH,
    horizons: Annotated[
        str,
        typer.Option(
            "--horizons",
            help="Comma-separated forecast horizons in 15-minute steps.",
        ),
    ] = DEFAULT_HORIZONS,
    lags: Annotated[
        str,
        typer.Option(
            "--lags",
            help="Comma-separated lag feature offsets in 15-minute steps.",
        ),
    ] = DEFAULT_LAGS,
    rolling_windows: Annotated[
        str,
        typer.Option(
            "--rolling-windows",
            help="Comma-separated shifted rolling windows in 15-minute steps.",
        ),
    ] = DEFAULT_ROLLING_WINDOWS,
    rolling_min_periods: Annotated[
        int,
        typer.Option(
            "--rolling-min-periods",
            min=1,
            help="Minimum shifted observations required for rolling statistics.",
        ),
    ] = 4,
    evaluation_days: Annotated[
        int,
        typer.Option(
            "--evaluation-days",
            min=1,
            help="Fallback final complete days used if no baseline manifest is available.",
        ),
    ] = 90,
    evaluation_start: Annotated[
        str | None,
        typer.Option(
            "--evaluation-start",
            help="Optional explicit first target timestamp for evaluation split.",
        ),
    ] = None,
    evaluation_end: Annotated[
        str | None,
        typer.Option(
            "--evaluation-end",
            help="Optional explicit last target timestamp retained in feature matrix.",
        ),
    ] = None,
    max_client_series: Annotated[
        int | None,
        typer.Option(
            "--max-client-series",
            min=1,
            help="Optional number of highest-load selected client series to include.",
        ),
    ] = None,
    include_aggregate: Annotated[
        bool,
        typer.Option(
            "--include-aggregate/--no-include-aggregate",
            help="Include aggregate_total in the feature matrix.",
        ),
    ] = True,
    validation_sample_rows: Annotated[
        int,
        typer.Option(
            "--validation-sample-rows",
            min=1,
            help="Rows to keep per horizon in feature_validation_sample.csv.",
        ),
    ] = 25,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite existing feature-engineering stage outputs."),
    ] = False,
) -> None:
    """Build leakage-safe supervised features for LightGBM forecasting."""
    parsed_horizons = parse_positive_int_list(horizons, option_name="--horizons")
    parsed_lags = parse_positive_int_list(lags, option_name="--lags")
    parsed_rolling_windows = parse_positive_int_list(
        rolling_windows,
        option_name="--rolling-windows",
    )

    reports_dir = reports_dir.resolve()
    tables_dir = reports_dir / "tables"
    output_path = output_path.resolve()
    output_paths = {
        "feature_matrix": output_path,
        "feature_engineering_report": reports_dir / "feature_engineering_report.md",
        "feature_manifest": reports_dir / "feature_manifest.json",
        "feature_summary": tables_dir / "feature_summary.csv",
        "feature_validation_sample": tables_dir / "feature_validation_sample.csv",
    }
    ensure_outputs_can_be_written(list(output_paths.values()), overwrite=overwrite)

    logger.info("Reading aggregate data: {}", aggregate_path)
    aggregate_data = pd.read_parquet(aggregate_path)
    logger.info("Reading selected long data: {}", long_selected_path)
    long_selected_data = pd.read_parquet(long_selected_path)

    panel_data = prepare_feature_panel(
        aggregate_data=aggregate_data,
        long_selected_data=long_selected_data,
        include_aggregate=include_aggregate,
        max_client_series=max_client_series,
    )
    logger.info(
        "Prepared feature panel with {} rows and {} series",
        len(panel_data),
        panel_data["unique_id"].nunique(),
    )

    eval_start, eval_end, eval_source = resolve_feature_evaluation_window(
        panel_data=panel_data,
        baseline_manifest_path=baseline_manifest_path,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        evaluation_days=evaluation_days,
    )
    logger.info("Feature split evaluation window: {} to {} ({})", eval_start, eval_end, eval_source)

    feature_matrix, feature_summary = build_feature_matrix(
        panel_data=panel_data,
        horizons=parsed_horizons,
        lags=parsed_lags,
        rolling_windows=parsed_rolling_windows,
        rolling_min_periods=rolling_min_periods,
        evaluation_start=eval_start,
        evaluation_end=eval_end,
        frequency_minutes=DEFAULT_FREQUENCY_MINUTES,
    )
    feature_columns = [
        column
        for column in feature_matrix.columns
        if column
        not in {
            "unique_id",
            "series_group",
            "origin_ds",
            "target_ds",
            "horizon_steps",
            "horizon_label",
            "split",
            "y",
            "target_grid_matches",
        }
        and pd.api.types.is_numeric_dtype(feature_matrix[column])
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_matrix.to_parquet(output_path, index=False)
    logger.info("Wrote feature matrix: {}", output_path)

    write_table(feature_summary, output_paths["feature_summary"])
    validation_sample = sample_feature_validation_rows(
        feature_matrix=feature_matrix,
        rows_per_horizon=validation_sample_rows,
    )
    write_table(validation_sample, output_paths["feature_validation_sample"])

    baseline_best_models = read_optional_baseline_best_models(baseline_best_models_path)
    report_text = render_feature_engineering_report(
        feature_matrix=feature_matrix,
        feature_summary=feature_summary,
        feature_columns=feature_columns,
        evaluation_start=eval_start,
        evaluation_end=eval_end,
        baseline_best_models=baseline_best_models,
    )
    output_paths["feature_engineering_report"].parent.mkdir(parents=True, exist_ok=True)
    output_paths["feature_engineering_report"].write_text(report_text, encoding="utf-8")
    logger.info("Wrote report: {}", output_paths["feature_engineering_report"])

    config = FeatureBuildConfig(
        horizons=parsed_horizons,
        lags=parsed_lags,
        rolling_windows=parsed_rolling_windows,
        rolling_min_periods=rolling_min_periods,
        include_aggregate=include_aggregate,
        max_client_series=max_client_series,
        evaluation_start=eval_start.isoformat(),
        evaluation_end=eval_end.isoformat(),
        frequency_minutes=DEFAULT_FREQUENCY_MINUTES,
    )
    split_counts = feature_matrix["split"].value_counts().to_dict()
    manifest = FeatureBuildManifest(
        stage="Leakage-Safe Feature Engineering",
        inputs={
            "aggregate_path": str(aggregate_path),
            "long_selected_path": str(long_selected_path),
            "baseline_manifest_path": str(baseline_manifest_path),
            "baseline_best_models_path": str(baseline_best_models_path),
        },
        parameters=config,
        data={
            "panel_rows": int(len(panel_data)),
            "series_count": int(panel_data["unique_id"].nunique()),
            "feature_matrix_rows": int(len(feature_matrix)),
            "feature_matrix_columns": int(feature_matrix.shape[1]),
            "feature_column_count": int(len(feature_columns)),
            "train_rows": int(split_counts.get("train", 0)),
            "evaluation_rows": int(split_counts.get("evaluation", 0)),
            "evaluation_window_source": eval_source,
        },
        outputs={name: str(path) for name, path in output_paths.items()},
        notes=[
            "Features are computed at forecast origin timestamps.",
            "Lag features use groupwise shift, and rolling features use shifted history.",
            "Target calendar features are included because future timestamps are known in advance.",
            "Split labels are based on target_ds to avoid future leakage.",
        ],
    )
    write_json(
        manifest.model_dump(mode="json"),
        output_paths["feature_manifest"],
    )

    console.print("\n[bold green]feature engineering complete.[/bold green]")
    console.print(f"Feature matrix: [cyan]{output_path}[/cyan]")
    console.print(f"Report: [cyan]{output_paths['feature_engineering_report']}[/cyan]")


if __name__ == "__main__":
    app()
