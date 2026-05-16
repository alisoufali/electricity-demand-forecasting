import lightgbm as lgb
import numpy as np
import pandas as pd

from .constants import MAX_VALIDATION_FRACTION_EXCLUSIVE, MIN_VALIDATION_TIMESTAMPS


def split_fit_validation(
    train_data: pd.DataFrame,
    validation_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training rows into chronological fit and validation partitions.

    Args:
        train_data: Rows whose target timestamps are before the evaluation window.
        validation_fraction: Fraction of final training timestamps used for validation.

    Returns:
        Tuple of ``(fit_data, validation_data)``.

    Raises:
        ValueError: If the input is empty or the validation fraction is invalid.
    """
    if train_data.empty:
        raise ValueError("Cannot split an empty training set")
    if validation_fraction <= 0.0 or validation_fraction >= MAX_VALIDATION_FRACTION_EXCLUSIVE:
        raise ValueError("validation_fraction must be greater than 0 and less than 0.5")

    unique_timestamps = np.array(sorted(train_data["target_ds"].dropna().unique()))
    if len(unique_timestamps) < MIN_VALIDATION_TIMESTAMPS:
        raise ValueError("Not enough unique target timestamps to create validation split")

    validation_steps = max(1, int(round(len(unique_timestamps) * validation_fraction)))
    validation_start = pd.Timestamp(unique_timestamps[-validation_steps])
    fit_data = train_data[train_data["target_ds"] < validation_start].copy()
    validation_data = train_data[train_data["target_ds"] >= validation_start].copy()
    if fit_data.empty or validation_data.empty:
        raise ValueError("Chronological fit/validation split produced an empty partition")
    return fit_data, validation_data


def sample_rows(
    data: pd.DataFrame,
    max_rows: int | None,
    random_state: int,
) -> pd.DataFrame:
    """Sample rows deterministically when a cap is configured.

    Args:
        data: Input rows.
        max_rows: Maximum rows to keep. ``None`` or values below one keep all rows.
        random_state: Random seed for sampling.

    Returns:
        Sampled rows sorted back into chronological order.
    """
    if max_rows is None or max_rows < 1 or len(data) <= max_rows:
        return data.copy()

    sample = data.sample(n=max_rows, random_state=random_state)
    return sample.sort_values(["unique_id", "target_ds"]).reset_index(drop=True)


def train_lightgbm_model(
    fit_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    feature_columns: list[str],
    model_parameters: dict[str, int | float | str],
    early_stopping_rounds: int,
    log_period: int,
) -> lgb.LGBMRegressor:
    """Train one LightGBM regressor.

    Args:
        fit_data: Chronological model fitting rows.
        validation_data: Chronological validation rows for early stopping.
        feature_columns: Model input columns.
        model_parameters: LightGBM sklearn-API parameters.
        early_stopping_rounds: Early-stopping patience. Values below one disable early stopping.
        log_period: LightGBM logging period. Values below one silence training logs.

    Returns:
        Fitted LightGBM regressor.
    """
    model = lgb.LGBMRegressor(**model_parameters)
    callbacks = [lgb.log_evaluation(max(0, log_period))]
    if early_stopping_rounds > 0:
        callbacks.append(lgb.early_stopping(early_stopping_rounds, verbose=False))

    model.fit(
        fit_data[feature_columns],
        fit_data["y"],
        eval_set=[(validation_data[feature_columns], validation_data["y"])],
        eval_metric="l1",
        callbacks=callbacks,
    )
    return model


def predict_with_model(
    model: lgb.LGBMRegressor,
    evaluation_data: pd.DataFrame,
    feature_columns: list[str],
    model_name: str,
) -> pd.DataFrame:
    """Generate evaluation predictions for a fitted model.

    Args:
        model: Fitted LightGBM regressor.
        evaluation_data: Evaluation rows.
        feature_columns: Model input columns.
        model_name: Name to write into the prediction table.

    Returns:
        Prediction table with actual and predicted values.
    """
    predictions = evaluation_data[
        [
            "unique_id",
            "series_group",
            "origin_ds",
            "target_ds",
            "horizon_steps",
            "horizon_label",
            "y",
        ]
    ].copy()
    predictions = predictions.rename(columns={"y": "y_true"})
    predictions["model"] = model_name
    predictions["y_pred"] = model.predict(evaluation_data[feature_columns])
    return predictions


def build_feature_importance_table(
    model: lgb.LGBMRegressor,
    feature_columns: list[str],
    series_group: str,
    horizon_steps: int,
    horizon_label: str,
    model_name: str,
) -> pd.DataFrame:
    """Create split/gain feature-importance rows for one LightGBM model.

    Args:
        model: Fitted LightGBM regressor.
        feature_columns: Ordered model input feature names.
        series_group: Series group modeled.
        horizon_steps: Forecast horizon steps.
        horizon_label: Human-readable horizon label.
        model_name: Model name.

    Returns:
        Feature importance table.
    """
    booster = model.booster_
    split_importance = booster.feature_importance(importance_type="split")
    gain_importance = booster.feature_importance(importance_type="gain")
    table = pd.DataFrame(
        {
            "series_group": series_group,
            "horizon_steps": horizon_steps,
            "horizon_label": horizon_label,
            "model": model_name,
            "feature": feature_columns,
            "importance_split": split_importance,
            "importance_gain": gain_importance,
        }
    )
    gain_total = float(table["importance_gain"].sum())
    if gain_total > 0.0:
        table["importance_gain_fraction"] = table["importance_gain"] / gain_total
    else:
        table["importance_gain_fraction"] = np.nan
    return table.sort_values(
        ["series_group", "horizon_steps", "importance_gain"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def summarize_training_run(
    fit_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    sampled_fit_rows: int,
    sampled_validation_rows: int,
    series_group: str,
    horizon_steps: int,
    horizon_label: str,
    model_name: str,
    best_iteration: int | None,
) -> dict[str, object]:
    """Summarize one model-training run.

    Args:
        fit_data: Full fit rows before optional sampling.
        validation_data: Full validation rows before optional sampling.
        evaluation_data: Evaluation rows.
        sampled_fit_rows: Rows used for model fitting.
        sampled_validation_rows: Rows used for early-stopping validation.
        series_group: Series group modeled.
        horizon_steps: Forecast horizon steps.
        horizon_label: Human-readable horizon label.
        model_name: Model name.
        best_iteration: LightGBM best iteration if available.

    Returns:
        Dictionary suitable for a summary table row.
    """
    return {
        "series_group": series_group,
        "horizon_steps": horizon_steps,
        "horizon_label": horizon_label,
        "model": model_name,
        "fit_rows_available": int(len(fit_data)),
        "validation_rows_available": int(len(validation_data)),
        "evaluation_rows": int(len(evaluation_data)),
        "fit_rows_used": int(sampled_fit_rows),
        "validation_rows_used": int(sampled_validation_rows),
        "series_count": int(evaluation_data["unique_id"].nunique()),
        "best_iteration": int(best_iteration) if best_iteration is not None else None,
    }
