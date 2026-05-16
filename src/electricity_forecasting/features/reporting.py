import pandas as pd


def render_feature_engineering_report(
    feature_matrix: pd.DataFrame,
    feature_summary: pd.DataFrame,
    feature_columns: list[str],
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    baseline_best_models: pd.DataFrame | None = None,
) -> str:
    """Render the feature engineering report as Markdown.

    Args:
        feature_matrix: Generated supervised feature matrix.
        feature_summary: Row-retention summary table.
        feature_columns: Model feature column names.
        evaluation_start: First evaluation target timestamp.
        evaluation_end: Last evaluation target timestamp.
        baseline_best_models: Optional best-baseline table for context.

    Returns:
        Markdown report text.
    """
    split_counts = feature_matrix["split"].value_counts().rename_axis("split").reset_index(name="rows")
    horizon_counts = (
        feature_matrix.groupby(["horizon_label", "horizon_steps"], observed=True)
        .size()
        .reset_index(name="rows")
        .sort_values("horizon_steps")
    )
    feature_preview = pd.DataFrame({"feature": feature_columns})
    summary_preview = feature_summary[feature_summary["unique_id"].isna()].head(20)

    sections = [
        "# feature-engineering stage Feature Engineering Report",
        "",
        "## Purpose",
        "",
        (
            "This report describes the leakage-safe supervised feature matrix generated for "
            "machine-learning forecasting. Features are attached to forecast-origin timestamps; "
            "targets are shifted into the future by each configured horizon."
        ),
        "",
        "## Leakage-safety contract",
        "",
        "- Feature rows are indexed by `origin_ds` and `target_ds`.",
        "- `y_origin` is the last observed value available at forecast origin.",
        "- `lag_*` features are shifted per series and never use target values.",
        "- `rolling_*` features are computed from `y_origin.shift(1)` per series.",
        "- Target calendar features are allowed because the future timestamp is known.",
        "- Split assignment is based on `target_ds`, not `origin_ds`.",
        "",
        "## Evaluation window inherited from baseline stage",
        "",
        f"- **Evaluation start**: {evaluation_start.isoformat()}",
        f"- **Evaluation end**: {evaluation_end.isoformat()}",
        "",
        "## Feature matrix shape",
        "",
        f"- Rows: {len(feature_matrix):,}",
        f"- Series: {feature_matrix['unique_id'].nunique():,}",
        f"- Horizons: {feature_matrix['horizon_steps'].nunique():,}",
        f"- Model feature columns: {len(feature_columns):,}",
        "",
        "## Rows by split",
        "",
        split_counts.to_markdown(index=False),
        "",
        "## Rows by horizon",
        "",
        horizon_counts.to_markdown(index=False),
        "",
        "## Feature columns",
        "",
        feature_preview.to_markdown(index=False),
        "",
        "## Row-retention summary",
        "",
        summary_preview.to_markdown(index=False),
    ]

    if baseline_best_models is not None and not baseline_best_models.empty:
        sections.extend(
            [
                "",
                "## baseline context",
                "",
                (
                    "The LightGBM models should compare against these best WAPE baselines "
                    "before claiming an improvement."
                ),
                "",
                baseline_best_models.to_markdown(index=False),
            ]
        )

    sections.extend(
        [
            "",
            "## Notes for LightGBM stage",
            "",
            "- Train models only on rows with `split == 'train'`.",
            "- Evaluate on rows with `split == 'evaluation'`.",
            "- Do not fit scalers or imputers on evaluation rows.",
            "- Keep WAPE and sMAPE as primary comparison metrics because clients may have zeros.",
            "- Use the same horizon labels as baseline stage for honest comparison.",
            "",
        ]
    )
    return "\n".join(sections)
