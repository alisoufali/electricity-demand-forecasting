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

from electricity_forecasting.models.ml import (
    DEFAULT_LIGHTGBM_PARAMETERS,
    DEFAULT_MODEL_NAME,
    add_series_identity_features,
    build_baseline_comparison,
    build_feature_importance_table,
    calculate_ml_metrics,
    filter_feature_matrix,
    get_model_feature_columns,
    load_feature_matrix,
    parse_comma_separated_values,
    parse_int_values,
    predict_with_model,
    read_baseline_metrics,
    sample_prediction_rows,
    sample_rows,
    split_fit_validation,
    summarize_training_run,
    train_lightgbm_model,
)
from electricity_forecasting.plotting import plot_ml_forecast_examples
from electricity_forecasting.schemas import MLForecastConfig, MLForecastManifest
from electricity_forecasting.splitting import ensure_outputs_can_be_written

app = typer.Typer(
    add_completion=False,
    help="Train LightGBM forecasting models from the supervised feature matrix.",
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


def write_json(data: dict[str, object], path: Path) -> None:
    """Write JSON with stable indentation.

    Args:
        data: JSON-compatible object.
        path: Output JSON path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MLForecastManifest.model_validate(data).model_dump_json(indent=2), encoding="utf-8")
    logger.info("Wrote manifest: {}", path)


def render_ml_model_report(
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    training_summary: pd.DataFrame,
    feature_importance: pd.DataFrame,
    manifest: MLForecastManifest,
) -> str:
    """Render the LightGBM forecasting report.

    Args:
        metrics: ML metrics by group/horizon/model.
        comparison: ML-vs-baseline comparison table.
        training_summary: Model training summary rows.
        feature_importance: Feature-importance table.
        manifest: Run manifest.

    Returns:
        Markdown report text.
    """
    metrics_preview = metrics.sort_values(["series_group", "horizon_steps", "wape"]).head(30)
    top_features = (
        feature_importance.sort_values(
            ["series_group", "horizon_steps", "importance_gain"],
            ascending=[True, True, False],
        )
        .groupby(["series_group", "horizon_steps"], group_keys=False)
        .head(12)
    )

    lines = [
        "# LightGBM Forecasting Report",
        "",
        "## Purpose",
        "",
        (
            "This report evaluates supervised LightGBM forecasting models trained on the "
            "leakage-safe feature matrix. Models are trained separately by series "
            "group and horizon so aggregate demand and individual smart-meter clients do not "
            "need to share a single scale-sensitive regressor."
        ),
        "",
        "## Leakage and validation contract",
        "",
        "- Features are computed at `origin_ds`; labels are future values at `target_ds`.",
        "- Train/evaluation assignment comes from feature-engineering stage and is based on `target_ds`.",
        ("- Early stopping uses the final chronological slice of the training split, not the evaluation split."),
        "- Evaluation metrics are computed only on rows where `split == evaluation`.",
        "- Baseline comparison uses `baseline_metrics.csv` where available.",
        "",
        "## Run configuration",
        "",
        f"- **Model name**: {manifest.parameters.model_name}",
        f"- **Horizons**: {', '.join(str(item) for item in manifest.parameters.horizons)} steps",
        f"- **Series groups**: {', '.join(manifest.parameters.series_groups)}",
        f"- **Validation fraction**: {manifest.parameters.validation_fraction}",
        f"- **Max train rows per model**: {manifest.parameters.max_train_rows_per_model}",
        f"- **Max validation rows per model**: {manifest.parameters.max_validation_rows_per_model}",
        f"- **Random seed**: {manifest.parameters.random_state}",
        "",
        "## Metrics by series group and horizon",
        "",
        metrics_preview.to_markdown(index=False),
        "",
    ]

    if not comparison.empty:
        comparison_preview = comparison.sort_values(["series_group", "horizon_steps"]).head(30)
        lines.extend(
            [
                "## Comparison against best baseline",
                "",
                comparison_preview.to_markdown(index=False),
                "",
            ]
        )

    lines.extend(
        [
            "## Training summary",
            "",
            training_summary.to_markdown(index=False),
            "",
            "## Top feature-importance rows",
            "",
            top_features.to_markdown(index=False),
            "",
            "## Interpretation notes",
            "",
            (
                "1. Use WAPE as the primary comparison because individual client series can "
                "have zero or near-zero values."
            ),
            (
                "2. If LightGBM does not beat the best seasonal baseline, this is still "
                "useful evidence that the seasonal structure is strong."
            ),
            (
                "3. Inspect the feature-importance table to verify that lag and rolling "
                "features dominate over pure calendar features."
            ),
            (
                "4. These predictions become useful inputs for residual-based anomaly "
                "detection in anomaly-detection stage."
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
    feature_matrix_path: Path = typer.Option(
        Path("data/processed/feature_matrix.parquet"),
        "--feature-matrix-path",
        help="Input feature matrix Parquet path.",
    ),
    baseline_metrics_path: Path = typer.Option(
        Path("reports/tables/baseline_metrics.csv"),
        "--baseline-metrics-path",
        help="baseline metrics CSV used for comparison.",
    ),
    output_predictions_path: Path = typer.Option(
        Path("data/interim/ml/ml_predictions.parquet"),
        "--output-predictions-path",
        help="Full ML evaluation predictions Parquet output path.",
    ),
    reports_dir: Path = typer.Option(
        Path("reports"),
        "--reports-dir",
        help="Reports directory for LightGBM stage outputs.",
    ),
    horizons: str = typer.Option(
        "4,96,672",
        "--horizons",
        help="Comma-separated forecast horizons in 15-minute steps.",
    ),
    series_groups: str = typer.Option(
        "aggregate,client",
        "--series-groups",
        help="Comma-separated series groups to model: aggregate,client.",
    ),
    max_client_series: int | None = typer.Option(
        None,
        "--max-client-series",
        min=1,
        help="Optional cap on client series ranked by training target volume.",
    ),
    max_train_rows_per_model: int | None = typer.Option(
        1_000_000,
        "--max-train-rows-per-model",
        min=1,
        help="Maximum fit rows per model. Use a large value for full training.",
    ),
    max_validation_rows_per_model: int | None = typer.Option(
        200_000,
        "--max-validation-rows-per-model",
        min=1,
        help="Maximum early-stopping validation rows per model.",
    ),
    validation_fraction: float = typer.Option(
        0.1,
        "--validation-fraction",
        min=0.01,
        max=0.49,
        help="Final fraction of training timestamps used for early stopping.",
    ),
    n_estimators: int = typer.Option(
        600,
        "--n-estimators",
        min=50,
        help="Maximum LightGBM boosting rounds.",
    ),
    learning_rate: float = typer.Option(
        0.05,
        "--learning-rate",
        min=0.001,
        max=1.0,
        help="LightGBM learning rate.",
    ),
    num_leaves: int = typer.Option(
        63,
        "--num-leaves",
        min=2,
        help="LightGBM number of leaves.",
    ),
    n_jobs: int = typer.Option(
        1,
        "--n-jobs",
        min=1,
        help="Number of CPU threads used by each LightGBM model.",
    ),
    early_stopping_rounds: int = typer.Option(
        50,
        "--early-stopping-rounds",
        min=0,
        help="Early stopping rounds. Use 0 to disable early stopping.",
    ),
    prediction_sample_rows: int = typer.Option(
        80,
        "--prediction-sample-rows",
        min=1,
        help="Rows per series-group/horizon/model to write to the CSV sample.",
    ),
    plot_series: str = typer.Option(
        "aggregate_total",
        "--plot-series",
        help="Series ID used for forecast example plot.",
    ),
    random_state: int = typer.Option(
        42,
        "--random-state",
        help="Random seed used for deterministic sampling and LightGBM.",
    ),
    log_period: int = typer.Option(
        0,
        "--log-period",
        min=0,
        help="LightGBM log period. 0 silences training logs.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing LightGBM stage artifacts.",
    ),
) -> None:
    """Train LightGBM forecasting models and compare them against baselines."""
    parsed_horizons = parse_int_values(horizons, option_name="--horizons")
    parsed_groups = parse_comma_separated_values(series_groups, option_name="--series-groups")
    invalid_groups = sorted(set(parsed_groups) - {"aggregate", "client"})
    if invalid_groups:
        raise ValueError(f"Invalid series groups: {invalid_groups}")

    reports_dir = reports_dir.resolve()
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    output_predictions_path = output_predictions_path.resolve()
    output_paths = {
        "ml_report": reports_dir / "ml_model_report.md",
        "ml_manifest": reports_dir / "ml_model_manifest.json",
        "ml_metrics": tables_dir / "ml_model_metrics.csv",
        "ml_metrics_by_series": tables_dir / "ml_model_metrics_by_series.csv",
        "ml_baseline_comparison": tables_dir / "ml_baseline_comparison.csv",
        "ml_feature_importance": tables_dir / "ml_feature_importance.csv",
        "ml_training_summary": tables_dir / "ml_training_summary.csv",
        "ml_model_predictions": tables_dir / "ml_model_predictions.csv",
        "ml_predictions_parquet": output_predictions_path,
        "ml_forecast_examples": figures_dir / "ml_forecast_examples.png",
    }
    ensure_outputs_can_be_written(list(output_paths.values()), overwrite=overwrite)

    logger.info("Reading feature matrix: {}", feature_matrix_path)
    feature_matrix = load_feature_matrix(feature_matrix_path)
    feature_matrix = filter_feature_matrix(
        data=feature_matrix,
        horizons=parsed_horizons,
        series_groups=parsed_groups,
        max_client_series=max_client_series,
    )
    feature_matrix, series_id_mapping = add_series_identity_features(feature_matrix)
    feature_columns = get_model_feature_columns(feature_matrix)
    logger.info(
        "Prepared ML matrix with {} rows, {} features, {} series",
        len(feature_matrix),
        len(feature_columns),
        feature_matrix["unique_id"].nunique(),
    )

    model_parameters = dict(DEFAULT_LIGHTGBM_PARAMETERS)
    model_parameters.update(
        {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }
    )

    prediction_frames: list[pd.DataFrame] = []
    importance_frames: list[pd.DataFrame] = []
    training_summary_rows: list[dict[str, object]] = []

    for series_group in parsed_groups:
        for horizon in parsed_horizons:
            model_data = feature_matrix[
                feature_matrix["series_group"].eq(series_group) & feature_matrix["horizon_steps"].eq(horizon)
            ].copy()
            if model_data.empty:
                logger.warning("No rows for group={} horizon={}; skipping", series_group, horizon)
                continue

            train_data = model_data[model_data["split"].eq("train")].copy()
            evaluation_data = model_data[model_data["split"].eq("evaluation")].copy()
            if train_data.empty or evaluation_data.empty:
                logger.warning(
                    "Missing train/evaluation rows for group={} horizon={}; skipping",
                    series_group,
                    horizon,
                )
                continue

            fit_data, validation_data = split_fit_validation(
                train_data=train_data,
                validation_fraction=validation_fraction,
            )
            sampled_fit = sample_rows(
                fit_data,
                max_rows=max_train_rows_per_model,
                random_state=random_state + horizon,
            )
            sampled_validation = sample_rows(
                validation_data,
                max_rows=max_validation_rows_per_model,
                random_state=random_state + horizon + 10_000,
            )
            horizon_label = str(model_data["horizon_label"].iloc[0])
            logger.info(
                ("Training {} for group={} horizon={} with fit_rows={} validation_rows={} evaluation_rows={}"),
                DEFAULT_MODEL_NAME,
                series_group,
                horizon_label,
                len(sampled_fit),
                len(sampled_validation),
                len(evaluation_data),
            )

            model = train_lightgbm_model(
                fit_data=sampled_fit,
                validation_data=sampled_validation,
                feature_columns=feature_columns,
                model_parameters=model_parameters,
                early_stopping_rounds=early_stopping_rounds,
                log_period=log_period,
            )
            predictions = predict_with_model(
                model=model,
                evaluation_data=evaluation_data,
                feature_columns=feature_columns,
                model_name=DEFAULT_MODEL_NAME,
            )
            prediction_frames.append(predictions)
            importance_frames.append(
                build_feature_importance_table(
                    model=model,
                    feature_columns=feature_columns,
                    series_group=series_group,
                    horizon_steps=horizon,
                    horizon_label=horizon_label,
                    model_name=DEFAULT_MODEL_NAME,
                )
            )
            training_summary_rows.append(
                summarize_training_run(
                    fit_data=fit_data,
                    validation_data=validation_data,
                    evaluation_data=evaluation_data,
                    sampled_fit_rows=len(sampled_fit),
                    sampled_validation_rows=len(sampled_validation),
                    series_group=series_group,
                    horizon_steps=horizon,
                    horizon_label=horizon_label,
                    model_name=DEFAULT_MODEL_NAME,
                    best_iteration=getattr(model, "best_iteration_", None),
                )
            )

    if not prediction_frames:
        raise ValueError("No ML predictions were generated")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    feature_importance = pd.concat(importance_frames, ignore_index=True)
    training_summary = pd.DataFrame(training_summary_rows).sort_values(["series_group", "horizon_steps"])
    metrics, metrics_by_series = calculate_ml_metrics(predictions)
    baseline_metrics = read_baseline_metrics(baseline_metrics_path)
    comparison = build_baseline_comparison(metrics, baseline_metrics)
    prediction_sample = sample_prediction_rows(predictions, rows_per_group=prediction_sample_rows)

    output_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_predictions_path, index=False)
    logger.info("Wrote prediction parquet: {}", output_predictions_path)
    write_table(metrics, output_paths["ml_metrics"])
    write_table(metrics_by_series, output_paths["ml_metrics_by_series"])
    write_table(comparison, output_paths["ml_baseline_comparison"])
    write_table(feature_importance, output_paths["ml_feature_importance"])
    write_table(training_summary, output_paths["ml_training_summary"])
    write_table(prediction_sample, output_paths["ml_model_predictions"])

    try:
        plot_ml_forecast_examples(
            predictions=predictions,
            output_path=output_paths["ml_forecast_examples"],
            unique_id=plot_series,
        )
    except ValueError as exc:
        logger.warning("Skipping ML forecast example plot: {}", exc)

    config = MLForecastConfig(
        horizons=parsed_horizons,
        series_groups=parsed_groups,
        model_name=DEFAULT_MODEL_NAME,
        max_client_series=max_client_series,
        max_train_rows_per_model=max_train_rows_per_model,
        max_validation_rows_per_model=max_validation_rows_per_model,
        validation_fraction=validation_fraction,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        early_stopping_rounds=early_stopping_rounds,
        n_jobs=n_jobs,
        random_state=random_state,
        feature_column_count=len(feature_columns),
    )
    manifest = MLForecastManifest(
        stage="Machine-Learning Forecasting",
        inputs={
            "feature_matrix_path": str(feature_matrix_path),
            "baseline_metrics_path": str(baseline_metrics_path),
        },
        parameters=config,
        data={
            "feature_rows_loaded": int(len(feature_matrix)),
            "feature_columns_used": int(len(feature_columns)),
            "series_count": int(feature_matrix["unique_id"].nunique()),
            "prediction_rows": int(len(predictions)),
            "models_trained": int(len(training_summary)),
            "series_id_mapping_size": int(len(series_id_mapping)),
        },
        outputs={name: str(path) for name, path in output_paths.items()},
        notes=[
            "LightGBM models are trained separately by series group and horizon.",
            "Early stopping uses only the final chronological slice of the training split.",
            "Evaluation metrics are computed on feature evaluation rows only.",
            ("The default training-row cap is a runtime compromise; remove or increase it for a final exhaustive run."),
        ],
    )
    output_paths["ml_report"].parent.mkdir(parents=True, exist_ok=True)
    output_paths["ml_report"].write_text(
        render_ml_model_report(
            metrics=metrics,
            comparison=comparison,
            training_summary=training_summary,
            feature_importance=feature_importance,
            manifest=manifest,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote report: {}", output_paths["ml_report"])
    write_json(manifest.model_dump(mode="json"), output_paths["ml_manifest"])

    console.print("\n[bold green]LightGBM forecasting complete.[/bold green]")
    console.print(f"Metrics: [cyan]{output_paths['ml_metrics']}[/cyan]")
    console.print(f"Report: [cyan]{output_paths['ml_report']}[/cyan]")


if __name__ == "__main__":
    app()
