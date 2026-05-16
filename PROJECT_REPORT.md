# Project Report — Electricity Demand Forecasting and Anomaly Detection

Generated: 2026-05-16T18:44:02.738084+00:00

## Executive summary

This project builds an end-to-end time-series forecasting and
anomaly-detection workflow for high-frequency electricity consumption
data. It covers the full applied forecasting lifecycle: raw data
acquisition, data validation, exploratory seasonal analysis,
leakage-safe supervised feature engineering, baseline forecasting,
LightGBM machine-learning forecasting, classical statistical
forecasting, lightweight neural forecasting, and anomaly detection.

The strongest practical result is the LightGBM model. It beat the best
baseline in **6/6** WAPE
comparisons on the native 15-minute evaluation grid.

## Dataset and data validation

The project uses the UCI ElectricityLoadDiagrams20112014 dataset, a
smart-meter-style electricity consumption dataset with 15-minute
observations and 370 anonymized client columns. Raw data is downloaded
with `scripts/fetch_data.py`, inspected with
`scripts/inspect_raw_data.py`, and converted into Parquet artifacts
with `scripts/build_processed_data.py`.

EDA and inspection found:

| topic                | finding                                                                                         | modeling_implication                                                                               |
|:---------------------|:------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------|
| Data continuity      | Aggregate series has 140256 rows and 0 missing 15-minute timestamps.                            | Chronological validation can use the native 15-minute grid.                                        |
| Client activity      | 370 clients have nonzero activity; 43 clients are zero for more than half of the observed rows. | Individual-client models should account for activation and sparsity effects.                       |
| Client concentration | The largest selected contributor by total load is MT_362.                                       | Aggregate demand can be smoother than individual loads, but high-load clients may dominate errors. |
| Anomaly candidates   | The strongest candidate anomalous day is 2015-01-01.                                            | Forecast residuals should be inspected in a later anomaly-detection stage.                         |

## Workflow design

The project uses a hybrid notebook + script workflow:

- Notebooks are used for exploration, visual reasoning, and explaining modeling decisions.
- Scripts are used for reproducible stage artifacts.
- Reusable logic lives under `src/electricity_forecasting/`.

Completed stages:

| stage                   | artifact                                     | summary                                                                                                                  |
|:------------------------|:---------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|
| EDA                     | reports/eda_report.md                        | Confirmed continuous 15-minute aggregate grid, strong daily/weekly seasonality, and client sparsity/activation effects.  |
| Baseline Forecasting    | reports/tables/baseline_metrics.csv          | Established last-value and seasonal-naive benchmarks for 1-hour, 24-hour, and 7-day horizons.                            |
| Feature Engineering     | data/processed/feature_matrix.parquet        | Built leakage-safe supervised feature matrix with 32 feature columns across aggregate and selected client series.        |
| LightGBM Forecasting    | reports/tables/ml_baseline_comparison.csv    | LightGBM beat the best baseline in 6/6 series-group/horizon comparisons by WAPE.                                         |
| Statistical Forecasting | reports/tables/statistical_model_metrics.csv | SARIMAX/ETS provided classical hourly selected-series references; 1/12 rows beat their sparse internal baseline by WAPE. |
| Anomaly Detection       | reports/tables/anomalies.csv                 | Generated 10000 candidate anomalies across residual, rolling-z, and daily pattern-break methods.                         |
| Neural Forecasting      | reports/tables/neural_model_metrics.csv      | NHITS completed lightweight CPU neural forecasting and beat its internal baseline in 1/6 comparisons by WAPE.            |

## Visual artifact index

The most useful figures for a quick portfolio review are:

- `reports/figures/aggregate_full_timeseries.png` — full aggregate
  demand history and scale.
- `reports/figures/aggregate_daily_profile.png` — daily seasonality.
- `reports/figures/aggregate_weekly_profile.png` — weekly seasonality.
- `reports/figures/ml_forecast_examples.png` — practical LightGBM forecast examples.
- `reports/figures/anomaly_forecast_examples.png` — anomaly candidates
  from forecast residuals.
- `reports/figures/neural_forecast_examples.png` — lightweight NHITS demonstration.

## Feature engineering

The supervised feature matrix uses explicit origin/target structure:

- `origin_ds`: timestamp where the forecast is made
- `target_ds`: timestamp being predicted
- `y_origin`: latest observed value at the forecast origin
- `y`: future target value
- `split`: chronological train/evaluation split

Features include origin calendar features, target calendar features,
cyclical calendar encodings, lags, and rolling-window statistics.
Rolling features are shifted before aggregation to avoid leakage.

The final feature matrix contains **32 feature columns**.

## Baseline forecasting

Baseline models include:

- last-value naive
- same-time-yesterday seasonal naive
- same-time-last-week seasonal naive
- rolling daily mean
- rolling weekly mean

Baselines are evaluated at 1-hour, 24-hour, and 7-day horizons. These
baselines are important because electricity demand has strong daily and
weekly seasonality.

## Machine-learning forecasting

The main practical model is LightGBM trained on leakage-safe lag,
rolling, and calendar features. Separate models are trained by series
group and horizon, which avoids forcing aggregate and client-level load
into a single scale-sensitive model.

LightGBM compared with the best baseline:

| Series group   | Horizon   | ML model                 |   ML WAPE (%) | Best baseline     |   Baseline WAPE (%) |   Relative WAPE improvement (%) |
|:---------------|:----------|:-------------------------|--------------:|:------------------|--------------------:|--------------------------------:|
| aggregate      | 1_hour    | lightgbm_global_by_group |          2.58 | seasonal_naive_1d |                4.77 |                           45.84 |
| aggregate      | 24_hours  | lightgbm_global_by_group |          3.97 | last_value        |                4.77 |                           16.78 |
| aggregate      | 7_days    | lightgbm_global_by_group |          5.43 | last_value        |                6.27 |                           13.42 |
| client         | 1_hour    | lightgbm_global_by_group |          8.63 | seasonal_naive_1d |               10.47 |                           17.59 |
| client         | 24_hours  | lightgbm_global_by_group |          9.62 | last_value        |               10.47 |                            8.11 |
| client         | 7_days    | lightgbm_global_by_group |         10.88 | last_value        |               12.07 |                            9.86 |

Interpretation: LightGBM is the recommended production-style model for
this portfolio project. It improves the baseline at every
aggregate/client horizon group and provides feature-importance
artifacts for explanation.

### Why LightGBM won

The strongest signal in this dataset is structured time dependence:
recent load, same-day behavior, same-week behavior, rolling local
level, and calendar position. LightGBM uses those leakage-safe
supervised features directly, handles nonlinear interactions between
them, and remains fast enough to train repeatedly on the native
15-minute grid. In contrast, the classical and neural modeling tracks
are intentionally scoped to selected hourly series for robustness and
portfolio demonstration, so they are best treated as supporting
evidence rather than the production-style recommendation.

## Classical statistical forecasting

statistical-modeling stage trains classical statistical models on
selected hourly series. SARIMAX and ETS are included as reference
methods. This stage demonstrates classical time-series modeling skill,
but it is intentionally scoped to selected series because full-panel
ARIMA/SARIMA over high-frequency client data would be slow and brittle.

## Neural forecasting

neural-forecasting stage runs NHITS with NeuralForecast on hourly
resampled selected series. This demonstrates modern neural forecasting
exposure while keeping runtime robust and CPU-friendly.

NHITS compared with its internal baseline:

| Series group   | Horizon   | Neural model   |   Neural WAPE (%) | Best internal baseline   |   Baseline WAPE (%) | Beat baseline by WAPE   |
|:---------------|:----------|:---------------|------------------:|:-------------------------|--------------------:|:------------------------|
| aggregate      | 1_hour    | nhits          |              2.28 | seasonal_naive_1w        |                6.87 | True                    |
| aggregate      | 24_hours  | nhits          |              5.93 | seasonal_naive_1w        |                2.58 | False                   |
| aggregate      | 7_days    | nhits          |             12.04 | seasonal_naive_1w        |               10.18 | False                   |
| client         | 1_hour    | nhits          |             12.08 | seasonal_naive_1d        |               11.45 | False                   |
| client         | 24_hours  | nhits          |              9.46 | seasonal_naive_1w        |                8.15 | False                   |
| client         | 7_days    | nhits          |             16.34 | seasonal_naive_1w        |               11.49 | False                   |

Interpretation: neural forecasting successfully runs end-to-end, but in
this lightweight configuration it should be framed as an experimental
demonstration rather than the strongest practical model.

## Anomaly detection

anomaly-detection stage detects candidate anomalies using:

- forecast residual robust z-scores
- rolling observed-value z-scores
- daily pattern-break scores

Anomaly method summary:

| anomaly_method          |   anomaly_count |   series_count |   max_anomaly_score |   mean_anomaly_score |
|:------------------------|----------------:|---------------:|--------------------:|---------------------:|
| forecast_residual       |            9942 |             31 |            518.769  |              9.82802 |
| daily_pattern_break     |              41 |             25 |             30.2913 |             10.3125  |
| rolling_observed_zscore |              17 |              3 |             26.962  |             10.5159  |

These are candidate anomalies, not confirmed real-world faults. Since
client IDs are anonymized and no operational metadata is available,
detected events require domain review before being interpreted as
faults or true incidents.

## Final recommendation

For a job-application portfolio story, the most important project result is:

> A reproducible electricity demand forecasting pipeline was built on
> real smart-meter-style data. After validating the data and building
> strong seasonal baselines, a leakage-safe LightGBM feature model
> improved WAPE across all aggregate and client forecasting horizons.
> The project also includes classical statistical forecasting, neural
> forecasting, and residual-based anomaly detection for a complete
> time-series analytics workflow.

## Limitations

- The data is anonymized, so there are no customer metadata, weather
  features, holiday calendars, tariffs, or operational labels.
- The anomaly detector produces candidate anomalies only.
- Statistical and neural models are evaluated on selected hourly
  series, not the full 15-minute panel.
- Neural forecasting is deliberately lightweight to keep the project
  robust on CPU and Python 3.13.

## Future work

- Add weather and calendar covariates.
- Add probabilistic forecasts and prediction intervals.
- Add richer rolling-origin backtesting.
- Add dashboard outputs for forecast and anomaly review.
- Try TFT/PatchTST after confirming runtime and GPU support.
