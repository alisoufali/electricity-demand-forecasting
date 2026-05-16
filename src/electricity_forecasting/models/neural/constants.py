SUPPORTED_NEURAL_MODELS = {"nhits", "nbeats"}
SUPPORTED_NEURAL_ACCELERATORS = {"cpu", "auto", "gpu"}
DEFAULT_NEURAL_MODEL_NAME = "neuralforecast_selected_series"
DEFAULT_HORIZON_LABELS_HOURLY = {
    1: "1_hour",
    24: "24_hours",
    168: "7_days",
}
NEURAL_CV_IDENTIFIER_COLUMNS = {"unique_id", "ds", "cutoff", "y"}
MIN_SERIES_ROWS_BUFFER = 10
