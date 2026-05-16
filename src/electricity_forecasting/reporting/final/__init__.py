from .cli import app, main
from .constants import OPTIONAL_REPORTS, PRIMARY_METRIC, REQUIRED_TABLES
from .tables import (
    build_artifact_inventory,
    build_final_model_comparison,
    build_ml_improvement_table,
    build_neural_summary_table,
    build_recommended_models,
    build_stage_summary,
)
from .templates import (
    build_final_model_report,
    build_job_application_summary,
    build_project_report,
    build_readme,
)

__all__ = [
    "OPTIONAL_REPORTS",
    "PRIMARY_METRIC",
    "REQUIRED_TABLES",
    "app",
    "build_artifact_inventory",
    "build_final_model_comparison",
    "build_final_model_report",
    "build_job_application_summary",
    "build_ml_improvement_table",
    "build_neural_summary_table",
    "build_project_report",
    "build_readme",
    "build_recommended_models",
    "build_stage_summary",
    "main",
]
