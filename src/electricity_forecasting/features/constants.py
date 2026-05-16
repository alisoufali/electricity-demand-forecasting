DEFAULT_LAGS = [1, 4, 96, 672]
DEFAULT_ROLLING_WINDOWS = [4, 96, 672]
DEFAULT_HORIZONS = [4, 96, 672]
DEFAULT_FREQUENCY_MINUTES = 15

IDENTIFIER_COLUMNS = [
    "unique_id",
    "series_group",
    "origin_ds",
    "target_ds",
    "horizon_steps",
    "horizon_label",
    "split",
]
TARGET_COLUMNS = ["y", "y_origin"]
