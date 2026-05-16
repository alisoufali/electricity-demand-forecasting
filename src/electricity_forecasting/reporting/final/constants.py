PRIMARY_METRIC = "wape"

REQUIRED_TABLES = {
    "baseline_metrics": "reports/tables/baseline_metrics.csv",
    "ml_metrics": "reports/tables/ml_model_metrics.csv",
    "ml_baseline_comparison": "reports/tables/ml_baseline_comparison.csv",
    "statistical_metrics": "reports/tables/statistical_model_metrics.csv",
    "statistical_baseline_comparison": "reports/tables/statistical_baseline_comparison.csv",
    "neural_metrics": "reports/tables/neural_model_metrics.csv",
    "neural_baseline_comparison": "reports/tables/neural_baseline_comparison.csv",
    "anomaly_method_summary": "reports/tables/anomaly_method_summary.csv",
    "anomaly_summary_by_series": "reports/tables/anomaly_summary_by_series.csv",
    "eda_key_findings": "reports/tables/eda_key_findings.csv",
    "feature_summary": "reports/tables/feature_summary.csv",
}

OPTIONAL_REPORTS = {
    "data_inspection_report": "reports/data_inspection_report.md",
    "eda_report": "reports/eda_report.md",
    "baseline_model_report": "reports/baseline_model_report.md",
    "feature_engineering_report": "reports/feature_engineering_report.md",
    "ml_model_report": "reports/ml_model_report.md",
    "statistical_model_report": "reports/statistical_model_report.md",
    "anomaly_detection_report": "reports/anomaly_detection_report.md",
    "neural_model_report": "reports/neural_model_report.md",
}
