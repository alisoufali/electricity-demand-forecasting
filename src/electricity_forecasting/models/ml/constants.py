DEFAULT_LIGHTGBM_PARAMETERS = {
    "objective": "regression",
    "n_estimators": 600,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 50,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": 1,
    "verbosity": -1,
}

IDENTIFIER_COLUMNS = {
    "unique_id",
    "series_group",
    "origin_ds",
    "target_ds",
    "horizon_steps",
    "horizon_label",
    "split",
    "target_grid_matches",
}
TARGET_COLUMNS = {"y", "y_true", "y_pred"}
DEFAULT_MODEL_NAME = "lightgbm_global_by_group"
MAX_VALIDATION_FRACTION_EXCLUSIVE = 0.5
MIN_VALIDATION_TIMESTAMPS = 10
