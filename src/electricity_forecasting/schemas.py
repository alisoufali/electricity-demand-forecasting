from pydantic import BaseModel, Field


class FeatureBuildConfig(BaseModel):
    """Configuration values recorded for feature generation."""

    horizons: list[int] = Field(
        ...,
        title="Forecast horizons",
        description="Forecast horizons measured in native 15-minute time steps.",
    )
    lags: list[int] = Field(
        ...,
        title="Lag features",
        description="Origin-time lag feature offsets measured in 15-minute time steps.",
    )
    rolling_windows: list[int] = Field(
        ...,
        title="Rolling windows",
        description="Trailing rolling window sizes measured in 15-minute time steps.",
    )
    rolling_min_periods: int = Field(
        ...,
        title="Rolling minimum periods",
        description="Minimum non-null shifted observations required for rolling features.",
    )
    include_aggregate: bool = Field(
        ...,
        title="Include aggregate series",
        description="Whether aggregate_total is included in the supervised feature matrix.",
    )
    max_client_series: int | None = Field(
        default=None,
        title="Maximum client series",
        description="Optional cap on selected client series, ranked by total load.",
    )
    evaluation_start: str | None = Field(
        default=None,
        title="Evaluation start",
        description="First target timestamp assigned to the evaluation split.",
    )
    evaluation_end: str | None = Field(
        default=None,
        title="Evaluation end",
        description="Last target timestamp retained for the evaluation split.",
    )
    frequency_minutes: int = Field(
        ...,
        title="Frequency minutes",
        description="Native interval length in minutes for the source time series.",
    )


class FeatureBuildManifest(BaseModel):
    """Manifest describing feature matrix generation outputs."""

    stage: str = Field(
        ...,
        title="Project stage",
        description="Human-readable project stage name.",
    )
    inputs: dict[str, str] = Field(
        ...,
        title="Input paths",
        description="Input artifact paths used to build the feature matrix.",
    )
    parameters: FeatureBuildConfig = Field(
        ...,
        title="Feature build parameters",
        description="Configuration values used during feature matrix generation.",
    )
    data: dict[str, int | float | str | None] = Field(
        ...,
        title="Data summary",
        description="Shape, split, and row-retention summary for generated features.",
    )
    outputs: dict[str, str] = Field(
        ...,
        title="Output paths",
        description="Generated feature-engineering stage artifact paths.",
    )
    notes: list[str] = Field(
        default_factory=list,
        title="Notes",
        description="Important assumptions, warnings, or design notes for the feature matrix.",
    )


class MLForecastConfig(BaseModel):
    """Configuration values recorded for LightGBM forecasting."""

    horizons: list[int] = Field(
        ...,
        title="Forecast horizons",
        description="Forecast horizons measured in native 15-minute time steps.",
    )
    series_groups: list[str] = Field(
        ...,
        title="Series groups",
        description="Series groups modeled by the ML stage.",
    )
    model_name: str = Field(
        ...,
        title="Model name",
        description="Human-readable model identifier written into metrics and predictions.",
    )
    max_client_series: int | None = Field(
        default=None,
        title="Maximum client series",
        description="Optional cap on client series retained for ML modeling.",
    )
    max_train_rows_per_model: int | None = Field(
        default=None,
        title="Maximum train rows per model",
        description="Optional cap on fitting rows used by each trained model.",
    )
    max_validation_rows_per_model: int | None = Field(
        default=None,
        title="Maximum validation rows per model",
        description="Optional cap on early-stopping validation rows used by each model.",
    )
    validation_fraction: float = Field(
        ...,
        title="Validation fraction",
        description="Final chronological fraction of training timestamps used for early stopping.",
    )
    n_estimators: int = Field(
        ...,
        title="Number of estimators",
        description="Maximum LightGBM boosting rounds.",
    )
    learning_rate: float = Field(
        ...,
        title="Learning rate",
        description="LightGBM learning rate.",
    )
    num_leaves: int = Field(
        ...,
        title="Number of leaves",
        description="LightGBM maximum leaves per tree.",
    )
    early_stopping_rounds: int = Field(
        ...,
        title="Early stopping rounds",
        description="LightGBM early-stopping patience in boosting rounds.",
    )
    n_jobs: int = Field(
        ...,
        title="CPU threads",
        description="Number of CPU threads used by each LightGBM model.",
    )
    random_state: int = Field(
        ...,
        title="Random seed",
        description="Random seed used for sampling and model training.",
    )
    feature_column_count: int = Field(
        ...,
        title="Feature column count",
        description="Number of model input feature columns used.",
    )


class MLForecastManifest(BaseModel):
    """Manifest describing LightGBM forecasting outputs."""

    stage: str = Field(
        ...,
        title="Project stage",
        description="Human-readable project stage name.",
    )
    inputs: dict[str, str] = Field(
        ...,
        title="Input paths",
        description="Input artifact paths used by the ML forecasting stage.",
    )
    parameters: MLForecastConfig = Field(
        ...,
        title="ML forecast parameters",
        description="Configuration values used during ML forecasting.",
    )
    data: dict[str, int | float | str | None] = Field(
        ...,
        title="Data summary",
        description="Shape, series, model, and prediction counts from LightGBM stage.",
    )
    outputs: dict[str, str] = Field(
        ...,
        title="Output paths",
        description="Generated LightGBM stage artifact paths.",
    )
    notes: list[str] = Field(
        default_factory=list,
        title="Notes",
        description="Important assumptions, warnings, or design notes for the ML stage.",
    )


class StatisticalForecastConfig(BaseModel):
    """Configuration values recorded for statistical forecasting."""

    models: list[str] = Field(
        ...,
        title="Statistical models",
        description="Classical statistical model names requested for statistical-modeling stage.",
    )
    resample_frequency: str = Field(
        ...,
        title="Resample frequency",
        description="Pandas frequency used to resample the high-frequency panel.",
    )
    resample_aggregation: str = Field(
        ...,
        title="Resample aggregation",
        description="Aggregation method applied during resampling.",
    )
    horizons: list[int] = Field(
        ...,
        title="Forecast horizons",
        description="Forecast horizons measured in resampled time steps.",
    )
    evaluation_days: int = Field(
        ...,
        title="Evaluation days",
        description="Number of final days retained for evaluation.",
    )
    evaluation_start: str = Field(
        ...,
        title="Evaluation start",
        description="First evaluation origin timestamp.",
    )
    evaluation_end: str = Field(
        ...,
        title="Evaluation end",
        description="Last target timestamp retained for evaluation.",
    )
    train_window_days: int = Field(
        ...,
        title="Train window days",
        description="Recent historical days retained for statistical model fitting.",
    )
    origin_stride_steps: int = Field(
        ...,
        title="Origin stride steps",
        description="Spacing between sparse rolling forecast origins in resampled steps.",
    )
    max_client_series: int = Field(
        ...,
        title="Maximum client series",
        description="Maximum number of selected client series modeled in statistical-modeling stage.",
    )
    include_aggregate: bool = Field(
        ...,
        title="Include aggregate",
        description="Whether the aggregate total series is included in statistical-modeling stage.",
    )
    sarimax_order: list[int] = Field(
        ...,
        title="SARIMAX order",
        description="Non-seasonal SARIMAX order p,d,q.",
    )
    sarimax_seasonal_order: list[int] = Field(
        ...,
        title="SARIMAX seasonal order",
        description="Seasonal SARIMAX order P,D,Q,s.",
    )
    ets_seasonal_periods: int = Field(
        ...,
        title="ETS seasonal periods",
        description="Seasonal period used by the ETS model in resampled steps.",
    )
    prophet_daily_seasonality: bool = Field(
        ...,
        title="Prophet daily seasonality",
        description="Whether daily seasonality is enabled when Prophet is requested.",
    )
    prophet_weekly_seasonality: bool = Field(
        ...,
        title="Prophet weekly seasonality",
        description="Whether weekly seasonality is enabled when Prophet is requested.",
    )
    random_state: int = Field(
        ...,
        title="Random seed",
        description="Random seed used for deterministic samples.",
    )


class StatisticalForecastManifest(BaseModel):
    """Manifest describing statistical forecasting outputs."""

    stage: str = Field(
        ...,
        title="Project stage",
        description="Human-readable project stage name.",
    )
    inputs: dict[str, str] = Field(
        ...,
        title="Input paths",
        description="Input artifact paths used by the statistical forecasting stage.",
    )
    parameters: StatisticalForecastConfig = Field(
        ...,
        title="Statistical forecast parameters",
        description="Configuration values used during statistical forecasting.",
    )
    data: dict[str, int | float | str | None] = Field(
        ...,
        title="Data summary",
        description="Shape, series, frequency, and prediction counts from statistical-modeling stage.",
    )
    outputs: dict[str, str] = Field(
        ...,
        title="Output paths",
        description="Generated statistical-modeling stage artifact paths.",
    )
    notes: list[str] = Field(
        default_factory=list,
        title="Notes",
        description="Important assumptions, warnings, or design notes for statistical-modeling stage.",
    )


class AnomalyDetectionConfig(BaseModel):
    """Configuration values recorded for anomaly detection."""

    prediction_source_path: str = Field(
        ...,
        title="Prediction source path",
        description="Forecast prediction artifact used as the main residual source.",
    )
    prediction_source_name: str = Field(
        ...,
        title="Prediction source name",
        description="Human-readable source name for the prediction artifact.",
    )
    horizons: list[int] | None = Field(
        default=None,
        title="Forecast horizons",
        description="Optional forecast horizons retained for residual anomaly scoring.",
    )
    models: list[str] | None = Field(
        default=None,
        title="Models",
        description="Optional model names retained for residual anomaly scoring.",
    )
    series_groups: list[str] | None = Field(
        default=None,
        title="Series groups",
        description="Optional series groups retained for anomaly detection.",
    )
    max_client_series: int | None = Field(
        default=None,
        title="Maximum client series",
        description="Optional cap on client series ranked by absolute target volume.",
    )
    residual_z_threshold: float = Field(
        ...,
        title="Residual z-score threshold",
        description="Absolute robust residual z-score threshold for forecast residual anomalies.",
    )
    percentage_error_threshold: float = Field(
        ...,
        title="Percentage error threshold",
        description="Absolute percentage error threshold for forecast residual anomalies.",
    )
    rolling_window_steps: int = Field(
        ...,
        title="Rolling window steps",
        description="Trailing observations used for rolling observed-value anomaly detection.",
    )
    rolling_min_periods: int = Field(
        ...,
        title="Rolling minimum periods",
        description="Minimum shifted observations required before rolling z-scores are valid.",
    )
    rolling_z_threshold: float = Field(
        ...,
        title="Rolling z-score threshold",
        description="Absolute rolling z-score threshold for observed-value anomalies.",
    )
    daily_z_threshold: float = Field(
        ...,
        title="Daily pattern-break z-score threshold",
        description="Absolute robust z-score threshold for daily pattern-break detection.",
    )
    daily_trailing_days: int = Field(
        ...,
        title="Daily trailing days",
        description="Trailing days used as daily pattern-break reference window.",
    )
    daily_min_periods: int = Field(
        ...,
        title="Daily minimum periods",
        description="Minimum previous days required before daily pattern-break scoring.",
    )
    preferred_observed_horizon_steps: int | None = Field(
        default=None,
        title="Preferred observed horizon steps",
        description="Horizon used to deduplicate actual observations for non-residual methods.",
    )
    preferred_observed_model: str | None = Field(
        default=None,
        title="Preferred observed model",
        description="Model used to deduplicate actual observations for non-residual methods.",
    )
    max_anomaly_rows: int | None = Field(
        default=None,
        title="Maximum anomaly rows",
        description="Optional cap on combined anomaly rows sorted by severity.",
    )


class AnomalyDetectionManifest(BaseModel):
    """Manifest describing anomaly detection outputs."""

    stage: str = Field(
        ...,
        title="Project stage",
        description="Human-readable project stage name.",
    )
    inputs: dict[str, str] = Field(
        ...,
        title="Input paths",
        description="Input artifact paths used by the anomaly detection stage.",
    )
    parameters: AnomalyDetectionConfig = Field(
        ...,
        title="Anomaly detection parameters",
        description="Configuration values used during anomaly detection.",
    )
    data: dict[str, int | float | str | None] = Field(
        ...,
        title="Data summary",
        description="Prediction and anomaly row counts from anomaly-detection stage.",
    )
    outputs: dict[str, str] = Field(
        ...,
        title="Output paths",
        description="Generated anomaly-detection stage artifact paths.",
    )
    notes: list[str] = Field(
        default_factory=list,
        title="Notes",
        description="Important assumptions, warnings, or design notes for anomaly-detection stage.",
    )


class NeuralForecastConfig(BaseModel):
    """Configuration values recorded for neural forecasting."""

    models: list[str] = Field(
        ...,
        title="Neural models",
        description="NeuralForecast model names requested for neural-forecasting stage.",
    )
    resample_frequency: str = Field(
        ...,
        title="Resample frequency",
        description="Pandas frequency used to resample the high-frequency panel.",
    )
    resample_aggregation: str = Field(
        ...,
        title="Resample aggregation",
        description="Aggregation method applied during resampling.",
    )
    horizons: list[int] = Field(
        ...,
        title="Forecast horizons",
        description="Forecast horizons measured in resampled time steps.",
    )
    n_windows: int = Field(
        ...,
        title="Cross-validation windows",
        description="Number of sparse NeuralForecast cross-validation windows.",
    )
    origin_stride_steps: int = Field(
        ...,
        title="Origin stride steps",
        description="Step size between neural cross-validation cutoffs.",
    )
    val_size: int = Field(
        ...,
        title="Validation size",
        description="Validation size passed to NeuralForecast cross-validation.",
    )
    history_days: int | None = Field(
        default=None,
        title="History days",
        description="Optional number of final days retained for lightweight neural training.",
    )
    max_client_series: int = Field(
        ...,
        title="Maximum client series",
        description="Maximum number of selected client series modeled in neural-forecasting stage.",
    )
    include_aggregate: bool = Field(
        ...,
        title="Include aggregate",
        description="Whether the aggregate total series is included in neural-forecasting stage.",
    )
    input_size_multiplier: int = Field(
        ...,
        title="Input size multiplier",
        description="Multiplier applied to each horizon to derive neural input size.",
    )
    min_input_size: int = Field(
        ...,
        title="Minimum input size",
        description="Minimum historical input window length.",
    )
    max_input_size: int = Field(
        ...,
        title="Maximum input size",
        description="Maximum historical input window length.",
    )
    max_steps: int = Field(
        ...,
        title="Maximum training steps",
        description="Maximum training steps for each neural model.",
    )
    learning_rate: float = Field(
        ...,
        title="Learning rate",
        description="Neural optimizer learning rate.",
    )
    batch_size: int = Field(
        ...,
        title="Batch size",
        description="NeuralForecast batch size.",
    )
    windows_batch_size: int = Field(
        ...,
        title="Windows batch size",
        description="Number of sampled windows per neural batch.",
    )
    accelerator: str = Field(
        ...,
        title="Neural accelerator",
        description="PyTorch Lightning accelerator used for NeuralForecast training.",
    )
    devices: int = Field(
        ...,
        title="Neural devices",
        description="Number of devices passed to NeuralForecast/PyTorch Lightning.",
    )
    random_state: int = Field(
        ...,
        title="Random seed",
        description="Random seed used for neural model initialization and sampling.",
    )


class NeuralForecastManifest(BaseModel):
    """Manifest describing neural forecasting outputs."""

    stage: str = Field(
        ...,
        title="Project stage",
        description="Human-readable project stage name.",
    )
    inputs: dict[str, str] = Field(
        ...,
        title="Input paths",
        description="Input artifact paths used by the neural forecasting stage.",
    )
    parameters: NeuralForecastConfig = Field(
        ...,
        title="Neural forecast parameters",
        description="Configuration values used during neural forecasting.",
    )
    data: dict[str, int | float | str | None] = Field(
        ...,
        title="Data summary",
        description="Shape, series, frequency, and prediction counts from neural-forecasting stage.",
    )
    outputs: dict[str, str] = Field(
        ...,
        title="Output paths",
        description="Generated neural-forecasting stage artifact paths.",
    )
    notes: list[str] = Field(
        default_factory=list,
        title="Notes",
        description="Important assumptions, warnings, or design notes for neural-forecasting stage.",
    )


class FinalReportConfig(BaseModel):
    """Configuration values recorded for final-reporting stage final reporting."""

    comparison_scopes: list[str] = Field(
        ...,
        title="Comparison scopes",
        description="Evaluation scopes included in the final model comparison table.",
    )
    primary_metric: str = Field(
        ...,
        title="Primary metric",
        description="Primary metric used for model ranking and final recommendations.",
    )
    generated_reports: list[str] = Field(
        ...,
        title="Generated reports",
        description="Human-readable report artifacts generated by final-reporting stage.",
    )
    generated_tables: list[str] = Field(
        ...,
        title="Generated tables",
        description="Machine-readable table artifacts generated by final-reporting stage.",
    )


class FinalReportManifest(BaseModel):
    """Manifest describing final-reporting stage final reporting and portfolio packaging outputs."""

    stage: str = Field(
        ...,
        title="Project stage",
        description="Human-readable project stage name.",
    )
    inputs: dict[str, str] = Field(
        ...,
        title="Input paths",
        description="Input report and table artifacts used to build the final package.",
    )
    parameters: FinalReportConfig = Field(
        ...,
        title="Final report parameters",
        description="Configuration values used during final report generation.",
    )
    data: dict[str, int | float | str | None] = Field(
        ...,
        title="Data summary",
        description="Summary values from the final report generation step.",
    )
    outputs: dict[str, str] = Field(
        ...,
        title="Output paths",
        description="Generated final-reporting stage artifact paths.",
    )
    notes: list[str] = Field(
        default_factory=list,
        title="Notes",
        description="Important assumptions, warnings, or design notes for final-reporting stage.",
    )
