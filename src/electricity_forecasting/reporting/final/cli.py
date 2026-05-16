# ruff: noqa: B008
from pathlib import Path

import typer
from loguru import logger

from electricity_forecasting.schemas import FinalReportConfig, FinalReportManifest

from .constants import OPTIONAL_REPORTS, PRIMARY_METRIC, REQUIRED_TABLES
from .io import (
    ensure_output_allowed,
    read_csv_table,
    remove_python_caches,
    write_csv,
    write_manifest,
    write_text,
)
from .tables import (
    build_artifact_inventory,
    build_final_model_comparison,
    build_ml_improvement_table,
    build_neural_summary_table,
    build_recommended_models,
    build_stage_summary,
    extract_key_numbers,
)
from .templates import (
    build_final_model_report,
    build_job_application_summary,
    build_project_report,
    build_readme,
)

app = typer.Typer(
    add_completion=False,
    help="Build final project reports, model-comparison tables, and portfolio summaries.",
)


@app.command()
def main(
    project_root: Path = typer.Option(
        Path("."),
        "--project-root",
        help="Repository root directory.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing final-report outputs.",
    ),
    clean_caches: bool = typer.Option(
        True,
        "--clean-caches/--keep-caches",
        help="Remove __pycache__ and *.pyc files after building reports.",
    ),
) -> None:
    """Build final reports and portfolio packaging artifacts."""
    project_root = project_root.resolve()
    reports_dir = project_root / "reports"
    tables_dir = reports_dir / "tables"

    output_paths = [
        project_root / "README.md",
        project_root / "PROJECT_REPORT.md",
        reports_dir / "final_model_report.md",
        reports_dir / "job_application_summary.md",
        reports_dir / "final_report_manifest.json",
        tables_dir / "final_model_comparison.csv",
        tables_dir / "final_recommended_models.csv",
        tables_dir / "final_stage_summary.csv",
        tables_dir / "final_artifact_inventory.csv",
    ]
    ensure_output_allowed(output_paths, overwrite=overwrite)

    tables = {name: read_csv_table(project_root, relative_path) for name, relative_path in REQUIRED_TABLES.items()}

    final_comparison = build_final_model_comparison(tables)
    recommended_models = build_recommended_models(final_comparison)
    stage_summary = build_stage_summary(tables)
    ml_improvements = build_ml_improvement_table(tables["ml_baseline_comparison"])
    neural_summary = build_neural_summary_table(tables["neural_baseline_comparison"])
    key_numbers = extract_key_numbers(tables)

    write_csv(tables_dir / "final_model_comparison.csv", final_comparison)
    write_csv(tables_dir / "final_recommended_models.csv", recommended_models)
    write_csv(tables_dir / "final_stage_summary.csv", stage_summary)
    write_text(
        project_root / "README.md",
        build_readme(ml_improvements, recommended_models, key_numbers),
    )
    write_text(
        project_root / "PROJECT_REPORT.md",
        build_project_report(
            ml_improvements=ml_improvements,
            neural_summary=neural_summary,
            stage_summary=stage_summary,
            anomaly_method_summary=tables["anomaly_method_summary"],
            eda_findings=tables["eda_key_findings"],
            key_numbers=key_numbers,
        ),
    )
    write_text(
        reports_dir / "final_model_report.md",
        build_final_model_report(
            final_comparison=final_comparison,
            recommended_models=recommended_models,
            ml_improvements=ml_improvements,
            neural_summary=neural_summary,
        ),
    )
    write_text(
        reports_dir / "job_application_summary.md",
        build_job_application_summary(ml_improvements),
    )

    artifact_inventory = build_artifact_inventory(project_root)
    write_csv(tables_dir / "final_artifact_inventory.csv", artifact_inventory)

    manifest = FinalReportManifest(
        stage="Final reporting and portfolio packaging",
        inputs={**REQUIRED_TABLES, **OPTIONAL_REPORTS},
        parameters=FinalReportConfig(
            comparison_scopes=sorted(final_comparison["comparison_scope"].unique().tolist()),
            primary_metric=PRIMARY_METRIC,
            generated_reports=[
                "README.md",
                "PROJECT_REPORT.md",
                "reports/final_model_report.md",
                "reports/job_application_summary.md",
            ],
            generated_tables=[
                "reports/tables/final_model_comparison.csv",
                "reports/tables/final_recommended_models.csv",
                "reports/tables/final_stage_summary.csv",
                "reports/tables/final_artifact_inventory.csv",
            ],
        ),
        data={
            "final_comparison_rows": int(len(final_comparison)),
            "recommended_model_rows": int(len(recommended_models)),
            "artifact_inventory_rows": int(len(artifact_inventory)),
            "ml_wins_vs_best_baseline": int(key_numbers["ml_wins"]),
            "ml_total_comparisons": int(key_numbers["ml_total"]),
            "candidate_anomaly_count": int(key_numbers["candidate_anomaly_count"]),
        },
        outputs={
            "readme": "README.md",
            "project_report": "PROJECT_REPORT.md",
            "final_model_report": "reports/final_model_report.md",
            "job_application_summary": "reports/job_application_summary.md",
            "final_model_comparison": "reports/tables/final_model_comparison.csv",
            "final_recommended_models": "reports/tables/final_recommended_models.csv",
            "final_stage_summary": "reports/tables/final_stage_summary.csv",
            "final_artifact_inventory": "reports/tables/final_artifact_inventory.csv",
        },
        notes=[
            "Native 15-minute LightGBM and baseline results are compared separately from hourly selected-series ",
            "statistical and neural results. Anomaly outputs are candidate anomalies, not confirmed operational ",
            "incidents. Neural forecasting is intentionally lightweight and CPU-friendly.",
        ],
    )
    write_manifest(reports_dir / "final_report_manifest.json", manifest)

    removed_count = 0
    if clean_caches:
        removed_count = remove_python_caches(project_root)
        logger.info("Removed {} Python cache entries", removed_count)

    typer.echo("\nfinal-reporting stage final reporting complete.")
    typer.echo("README: README.md")
    typer.echo("Project report: PROJECT_REPORT.md")
    typer.echo("Final model report: reports/final_model_report.md")
    typer.echo("Final comparison: reports/tables/final_model_comparison.csv")
    if clean_caches:
        typer.echo(f"Removed Python cache entries: {removed_count}")
