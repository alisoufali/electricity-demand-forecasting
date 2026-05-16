from pathlib import Path

import pandas as pd

from .constants import PRIMARY_METRIC


def select_best_baselines(baseline_metrics: pd.DataFrame) -> pd.DataFrame:
    """Select the best baseline by WAPE for each series group and horizon.

    Args:
        baseline_metrics: baseline metrics table.

    Returns:
        Best baseline rows with final-comparison columns.
    """
    sort_columns = ["series_group", "horizon_label", PRIMARY_METRIC]
    best = (
        baseline_metrics.sort_values(sort_columns)
        .groupby(["series_group", "horizon_label"], as_index=False)
        .head(1)
        .copy()
    )
    best["stage"] = "baseline_benchmark"
    best["model_family"] = "baseline"
    best["comparison_scope"] = "native_15min_full_evaluation"
    best["evaluation_frequency"] = "15min"
    best["model_role"] = "best baseline benchmark"
    return best


def normalize_metric_table(
    table: pd.DataFrame,
    stage: str,
    model_family: str,
    comparison_scope: str,
    evaluation_frequency: str,
    model_role: str,
) -> pd.DataFrame:
    """Normalize a model metrics table for final comparison.

    Args:
        table: Metrics table with common forecast metric columns.
        stage: Project stage identifier.
        model_family: High-level model family.
        comparison_scope: Description of the evaluation scope.
        evaluation_frequency: Frequency of the evaluation grid.
        model_role: Human-readable role of the model.

    Returns:
        Normalized final-comparison table fragment.
    """
    normalized = table.copy()
    normalized["stage"] = stage
    normalized["model_family"] = model_family
    normalized["comparison_scope"] = comparison_scope
    normalized["evaluation_frequency"] = evaluation_frequency
    normalized["model_role"] = model_role
    return normalized


def build_final_model_comparison(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the final model comparison table across project stages.

    Args:
        tables: Dictionary of named source tables.

    Returns:
        Final model comparison table.
    """
    fragments = [
        select_best_baselines(tables["baseline_metrics"]),
        normalize_metric_table(
            table=tables["ml_metrics"],
            stage="lightgbm_ml",
            model_family="machine_learning",
            comparison_scope="native_15min_full_evaluation",
            evaluation_frequency="15min",
            model_role="recommended practical forecasting model",
        ),
        normalize_metric_table(
            table=tables["statistical_metrics"],
            stage="statistical_models",
            model_family="classical_statistical",
            comparison_scope="hourly_selected_statistical_evaluation",
            evaluation_frequency="1h",
            model_role="classical reference model",
        ),
        normalize_metric_table(
            table=tables["neural_metrics"],
            stage="neural_nhits",
            model_family="neural_forecasting",
            comparison_scope="hourly_selected_neural_evaluation",
            evaluation_frequency="1h",
            model_role="lightweight neural demonstration",
        ),
    ]
    comparison = pd.concat(fragments, ignore_index=True, sort=False)
    comparison["rank_within_scope"] = (
        comparison.sort_values(PRIMARY_METRIC).groupby(["comparison_scope", "series_group", "horizon_label"]).cumcount()
        + 1
    )
    comparison["is_best_within_scope"] = comparison["rank_within_scope"] == 1

    preferred_columns = [
        "comparison_scope",
        "evaluation_frequency",
        "stage",
        "model_family",
        "model_role",
        "series_group",
        "horizon_steps",
        "horizon_label",
        "model",
        "n_obs",
        "zero_actual_count",
        "mape_valid_count",
        "mae",
        "rmse",
        "bias",
        "mape",
        "smape",
        "wape",
        "rank_within_scope",
        "is_best_within_scope",
    ]
    existing_columns = [column for column in preferred_columns if column in comparison.columns]
    remaining_columns = [column for column in comparison.columns if column not in existing_columns]
    return comparison[existing_columns + remaining_columns].sort_values(
        ["comparison_scope", "series_group", "horizon_label", "rank_within_scope", "stage"]
    )


def build_recommended_models(final_comparison: pd.DataFrame) -> pd.DataFrame:
    """Build practical model recommendations from the final comparison.

    Args:
        final_comparison: Final model comparison table.

    Returns:
        Recommended model table for portfolio reporting.
    """
    native_scope = final_comparison[final_comparison["comparison_scope"] == "native_15min_full_evaluation"].copy()
    recommended = (
        native_scope.sort_values(PRIMARY_METRIC)
        .groupby(["series_group", "horizon_label"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    return recommended[
        [
            "series_group",
            "horizon_label",
            "stage",
            "model_family",
            "model",
            "wape",
            "mae",
            "rmse",
            "n_obs",
            "model_role",
        ]
    ]


def count_boolean_column(table: pd.DataFrame, column: str) -> int:
    """Count truthy values in a boolean-like table column.

    Args:
        table: DataFrame containing the requested column.
        column: Column name to count.

    Returns:
        Number of truthy values, or zero when the column is absent.
    """
    if column not in table.columns:
        return 0
    return int(table[column].fillna(False).astype(bool).sum())


def build_stage_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a compact table summarizing completed project stages.

    Args:
        tables: Dictionary of named source tables.

    Returns:
        Stage summary DataFrame.
    """
    ml_comparison = tables["ml_baseline_comparison"]
    neural_comparison = tables["neural_baseline_comparison"]
    statistical_comparison = tables["statistical_baseline_comparison"]
    anomaly_method = tables["anomaly_method_summary"]
    feature_summary = tables["feature_summary"]

    rows = [
        {
            "stage": "EDA",
            "artifact": "reports/eda_report.md",
            "summary": (
                "Confirmed continuous 15-minute aggregate grid, strong daily/weekly seasonality, and client "
                "sparsity/activation effects."
            ),
        },
        {
            "stage": "Baseline Forecasting",
            "artifact": "reports/tables/baseline_metrics.csv",
            "summary": "Established last-value and seasonal-naive benchmarks for 1-hour, 24-hour, and 7-day horizons.",
        },
        {
            "stage": "Feature Engineering",
            "artifact": "data/processed/feature_matrix.parquet",
            "summary": (
                f"Built leakage-safe supervised feature matrix with {int(feature_summary['feature_columns'].max())} "
                "feature columns across aggregate and selected client series."
            ),
        },
        {
            "stage": "LightGBM Forecasting",
            "artifact": "reports/tables/ml_baseline_comparison.csv",
            "summary": (
                "LightGBM beat the best baseline in "
                f"{int(ml_comparison['beats_best_baseline_by_wape'].sum())}/{len(ml_comparison)} series-group/horizon "
                "comparisons by WAPE."
            ),
        },
        {
            "stage": "Statistical Forecasting",
            "artifact": "reports/tables/statistical_model_metrics.csv",
            "summary": (
                "SARIMAX/ETS provided classical hourly selected-series references; "
                f"{count_boolean_column(statistical_comparison, 'beats_sparse_baseline_by_wape')}/"
                f"{len(statistical_comparison)} rows beat their sparse internal baseline by WAPE."
            ),
        },
        {
            "stage": "Anomaly Detection",
            "artifact": "reports/tables/anomalies.csv",
            "summary": (
                f"Generated {int(anomaly_method['anomaly_count'].sum())} candidate anomalies across residual, "
                "rolling-z, and daily pattern-break methods."
            ),
        },
        {
            "stage": "Neural Forecasting",
            "artifact": "reports/tables/neural_model_metrics.csv",
            "summary": (
                "NHITS completed lightweight CPU neural forecasting and beat its internal baseline in "
                f"{int(neural_comparison['beats_best_baseline_by_wape'].sum())}/{len(neural_comparison)} comparisons "
                "by WAPE."
            ),
        },
    ]
    return pd.DataFrame(rows)


def build_artifact_inventory(project_root: Path) -> pd.DataFrame:
    """Build a compact inventory of important final artifacts.

    Args:
        project_root: Repository root directory.

    Returns:
        Artifact inventory table.
    """
    patterns = [
        "README.md",
        "PROJECT_REPORT.md",
        "reports/*.md",
        "reports/*_manifest.json",
        "reports/tables/*.csv",
        "reports/figures/*.png",
        "notebooks/*.ipynb",
        "scripts/*.py",
        "src/electricity_forecasting/**/*.py",
    ]
    rows: list[dict[str, object]] = []
    for pattern in patterns:
        for path in sorted(project_root.glob(pattern)):
            if "__pycache__" in path.parts:
                continue
            rows.append(
                {
                    "path": str(path.relative_to(project_root)),
                    "size_bytes": path.stat().st_size,
                    "artifact_type": infer_artifact_type(path),
                }
            )
    return pd.DataFrame(rows).drop_duplicates("path").sort_values("path")


def infer_artifact_type(path: Path) -> str:  # noqa: PLR0911
    """Infer a simple artifact type from a path.

    Args:
        path: Artifact path.

    Returns:
        Artifact type label.
    """
    suffix = path.suffix.lower()
    if suffix == ".md":
        return "markdown_report"
    if suffix == ".csv":
        return "table"
    if suffix == ".json":
        return "manifest"
    if suffix == ".png":
        return "figure"
    if suffix == ".ipynb":
        return "notebook"
    if suffix == ".py":
        return "python_code"
    return "other"


def extract_key_numbers(tables: dict[str, pd.DataFrame]) -> dict[str, object]:
    """Extract reusable key numbers for reports.

    Args:
        tables: Dictionary of named source tables.

    Returns:
        Dictionary of report-ready summary values.
    """
    ml_comparison = tables["ml_baseline_comparison"]
    neural_comparison = tables["neural_baseline_comparison"]
    anomaly_method = tables["anomaly_method_summary"]
    eda_findings = tables["eda_key_findings"]
    feature_summary = tables["feature_summary"]

    aggregate_rows = None
    continuity_rows = eda_findings[eda_findings["topic"].str.contains("continuity", case=False)]
    if not continuity_rows.empty:
        aggregate_rows = continuity_rows.iloc[0]["finding"]

    ml_wins = int(ml_comparison["beats_best_baseline_by_wape"].sum())
    neural_wins = int(neural_comparison["beats_best_baseline_by_wape"].sum())
    return {
        "ml_wins": ml_wins,
        "ml_total": int(len(ml_comparison)),
        "neural_wins": neural_wins,
        "neural_total": int(len(neural_comparison)),
        "candidate_anomaly_count": int(anomaly_method["anomaly_count"].sum()),
        "feature_column_count": int(feature_summary["feature_columns"].max()),
        "aggregate_continuity_finding": aggregate_rows,
    }


def build_ml_improvement_table(ml_baseline_comparison: pd.DataFrame) -> pd.DataFrame:
    """Build a compact LightGBM-vs-baseline improvement table.

    Args:
        ml_baseline_comparison: LightGBM-vs-baseline comparison table.

    Returns:
        Human-readable improvement table.
    """
    columns = [
        "series_group",
        "horizon_label",
        "model",
        "ml_wape",
        "best_baseline_model",
        "best_baseline_wape",
        "wape_relative_improvement_pct",
    ]
    table = ml_baseline_comparison[columns].copy()
    table = table.rename(
        columns={
            "series_group": "Series group",
            "horizon_label": "Horizon",
            "model": "ML model",
            "ml_wape": "ML WAPE (%)",
            "best_baseline_model": "Best baseline",
            "best_baseline_wape": "Baseline WAPE (%)",
            "wape_relative_improvement_pct": "Relative WAPE improvement (%)",
        }
    )
    for column in ["ML WAPE (%)", "Baseline WAPE (%)", "Relative WAPE improvement (%)"]:
        table[column] = table[column].map(lambda value: round(float(value), 2))
    return table


def build_neural_summary_table(neural_baseline_comparison: pd.DataFrame) -> pd.DataFrame:
    """Build a compact neural-vs-baseline summary table.

    Args:
        neural_baseline_comparison: neural-vs-baseline comparison table.

    Returns:
        Human-readable neural comparison table.
    """
    columns = [
        "series_group",
        "horizon_label",
        "model",
        "neural_wape",
        "best_baseline_model",
        "best_baseline_wape",
        "beats_best_baseline_by_wape",
    ]
    table = neural_baseline_comparison[columns].copy()
    table = table.rename(
        columns={
            "series_group": "Series group",
            "horizon_label": "Horizon",
            "model": "Neural model",
            "neural_wape": "Neural WAPE (%)",
            "best_baseline_model": "Best internal baseline",
            "best_baseline_wape": "Baseline WAPE (%)",
            "beats_best_baseline_by_wape": "Beat baseline by WAPE",
        }
    )
    for column in ["Neural WAPE (%)", "Baseline WAPE (%)"]:
        table[column] = table[column].map(lambda value: round(float(value), 2))
    return table
