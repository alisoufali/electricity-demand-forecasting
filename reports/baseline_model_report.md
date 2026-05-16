# baseline stage Baseline Forecasting Report

## Purpose

This report evaluates leakage-safe baseline forecasts for aggregate electricity demand and selected smart-meter client series. These baselines become the benchmark that all later ML, statistical, and neural models must beat.

## EDA-informed design decisions

- The aggregate 15-minute series is continuous, so chronological target windows can use the native grid.
- The final partial day is excluded by default when the raw series ends before a full day is available.
- Daily and weekly seasonal baselines are included because EDA showed strong autocorrelation at 96 and 672 lags.
- WAPE and sMAPE are emphasized because individual clients may contain zero or near-zero intervals.
- Seasonal predictions are target-slot aligned but only use values available at the forecast origin.

## Evaluation setup

- **Evaluation start**: 2014-10-03T00:00:00
- **Evaluation end**: 2014-12-31T23:45:00
- **Evaluation days requested**: 90
- **Excluded partial final day**: True
- **Horizons**: 4, 96, 672 steps
- **Series evaluated**: 31
- **Prediction rows**: 4017600

## Baseline models

- **last_value**: Repeat the value observed at the forecast origin.
- **seasonal_naive_1d**: Repeat the most recent observed value aligned to the target 15-minute slot with a 1-day seasonal period.
- **seasonal_naive_1w**: Repeat the most recent observed value aligned to the target 15-minute slot with a 1-week seasonal period.
- **rolling_mean_1d**: Use the trailing 96-step mean available at the forecast origin.
- **rolling_mean_1w**: Use the trailing 672-step mean available at the forecast origin.

## Best baseline by WAPE

| series_group   |   horizon_steps | horizon_label   | model             |   n_obs |   zero_actual_count |   mape_valid_count |       mae |     rmse |      bias |     mape |   smape |     wape |
|:---------------|----------------:|:----------------|:------------------|--------:|--------------------:|-------------------:|----------:|---------:|----------:|---------:|--------:|---------:|
| aggregate      |               4 | 1_hour          | seasonal_naive_1d |    8640 |                   0 |               8640 | 10070.6   | 18251.9  |  851.987  |  5.11783 | 4.99152 |  4.76567 |
| aggregate      |              96 | 24_hours        | last_value        |    8640 |                   0 |               8640 | 10070.6   | 18251.9  |  851.987  |  5.11783 | 4.99152 |  4.76567 |
| aggregate      |             672 | 7_days          | last_value        |    8640 |                   0 |               8640 | 13248.5   | 21793.9  | 4882.39   |  6.23927 | 5.85213 |  6.26955 |
| client         |               4 | 1_hour          | seasonal_naive_1d |  259200 |                 242 |             258958 |   508.862 |  1706.52 |   24.2797 | 10.7211  | 9.6853  | 10.4735  |
| client         |              96 | 24_hours        | last_value        |  259200 |                 242 |             258958 |   508.862 |  1706.52 |   24.2797 | 10.7211  | 9.6853  | 10.4735  |
| client         |             672 | 7_days          | last_value        |  259200 |                 242 |             258958 |   586.186 |  2374.23 |  141.017  | 10.8088  | 9.69977 | 12.065   |

## Metrics preview

| series_group   |   horizon_steps | horizon_label   | model             |   n_obs |   zero_actual_count |   mape_valid_count |       mae |     rmse |        bias |     mape |    smape |     wape |
|:---------------|----------------:|:----------------|:------------------|--------:|--------------------:|-------------------:|----------:|---------:|------------:|---------:|---------:|---------:|
| aggregate      |               4 | 1_hour          | seasonal_naive_1d |    8640 |                   0 |               8640 | 10070.6   | 18251.9  |  851.987    |  5.11783 |  4.99152 |  4.76567 |
| aggregate      |               4 | 1_hour          | seasonal_naive_1w |    8640 |                   0 |               8640 | 13248.5   | 21793.9  | 4882.39     |  6.23927 |  5.85213 |  6.26955 |
| aggregate      |               4 | 1_hour          | last_value        |    8640 |                   0 |               8640 | 14786.4   | 22190.7  |   37.3519   |  7.59044 |  7.49977 |  6.99735 |
| aggregate      |               4 | 1_hour          | rolling_mean_1d   |    8640 |                   0 |               8640 | 57709.9   | 62944.2  |  617.006    | 31.9412  | 28.3506  | 27.3099  |
| aggregate      |               4 | 1_hour          | rolling_mean_1w   |    8640 |                   0 |               8640 | 58156.6   | 63779.1  | 2264.91     | 32.5199  | 28.5956  | 27.5213  |
| aggregate      |              96 | 24_hours        | last_value        |    8640 |                   0 |               8640 | 10070.6   | 18251.9  |  851.987    |  5.11783 |  4.99152 |  4.76567 |
| aggregate      |              96 | 24_hours        | seasonal_naive_1d |    8640 |                   0 |               8640 | 10070.6   | 18251.9  |  851.987    |  5.11783 |  4.99152 |  4.76567 |
| aggregate      |              96 | 24_hours        | seasonal_naive_1w |    8640 |                   0 |               8640 | 13248.5   | 21793.9  | 4882.39     |  6.23927 |  5.85213 |  6.26955 |
| aggregate      |              96 | 24_hours        | rolling_mean_1w   |    8640 |                   0 |               8640 | 58240.3   | 64112.2  | 2914.25     | 32.6789  | 28.629   | 27.5609  |
| aggregate      |              96 | 24_hours        | rolling_mean_1d   |    8640 |                   0 |               8640 | 58598.9   | 64344.2  | 1209.21     | 32.6492  | 28.8574  | 27.7306  |
| aggregate      |             672 | 7_days          | last_value        |    8640 |                   0 |               8640 | 13248.5   | 21793.9  | 4882.39     |  6.23927 |  5.85213 |  6.26955 |
| aggregate      |             672 | 7_days          | seasonal_naive_1d |    8640 |                   0 |               8640 | 13248.5   | 21793.9  | 4882.39     |  6.23927 |  5.85213 |  6.26955 |
| aggregate      |             672 | 7_days          | seasonal_naive_1w |    8640 |                   0 |               8640 | 13248.5   | 21793.9  | 4882.39     |  6.23927 |  5.85213 |  6.26955 |
| aggregate      |             672 | 7_days          | rolling_mean_1w   |    8640 |                   0 |               8640 | 57965.7   | 64902.1  | 6744.94     | 33.0582  | 28.4618  | 27.431   |
| aggregate      |             672 | 7_days          | rolling_mean_1d   |    8640 |                   0 |               8640 | 58015.6   | 64800    | 5330.62     | 32.9004  | 28.4974  | 27.4546  |
| client         |               4 | 1_hour          | seasonal_naive_1d |  259200 |                 242 |             258958 |   508.862 |  1706.52 |   24.2797   | 10.7211  |  9.6853  | 10.4735  |
| client         |               4 | 1_hour          | last_value        |  259200 |                 242 |             258958 |   544.29  |  2200.68 |    0.996876 | 11.9076  | 10.8373  | 11.2027  |
| client         |               4 | 1_hour          | seasonal_naive_1w |  259200 |                 242 |             258958 |   586.186 |  2374.23 |  141.017    | 10.8088  |  9.69977 | 12.065   |
| client         |               4 | 1_hour          | rolling_mean_1d   |  259200 |                 242 |             258958 |  1525.06  |  4690.06 |   17.3725   | 40.4743  | 29.9783  | 31.3891  |
| client         |               4 | 1_hour          | rolling_mean_1w   |  259200 |                 242 |             258958 |  1560.96  |  4776    |   66.985    | 41.4477  | 30.3747  | 32.1279  |
| client         |              96 | 24_hours        | last_value        |  259200 |                 242 |             258958 |   508.862 |  1706.52 |   24.2797   | 10.7211  |  9.6853  | 10.4735  |
| client         |              96 | 24_hours        | seasonal_naive_1d |  259200 |                 242 |             258958 |   508.862 |  1706.52 |   24.2797   | 10.7211  |  9.6853  | 10.4735  |
| client         |              96 | 24_hours        | seasonal_naive_1w |  259200 |                 242 |             258958 |   586.186 |  2374.23 |  141.017    | 10.8088  |  9.69977 | 12.065   |
| client         |              96 | 24_hours        | rolling_mean_1w   |  259200 |                 242 |             258958 |  1567.56  |  4810.3  |   85.8032   | 41.6892  | 30.4303  | 32.2638  |
| client         |              96 | 24_hours        | rolling_mean_1d   |  259200 |                 242 |             258958 |  1586.23  |  4785.38 |   35.1779   | 41.861   | 31.0011  | 32.6482  |
| client         |             672 | 7_days          | last_value        |  259200 |                 242 |             258958 |   586.186 |  2374.23 |  141.017    | 10.8088  |  9.69977 | 12.065   |
| client         |             672 | 7_days          | seasonal_naive_1d |  259200 |                 242 |             258958 |   586.186 |  2374.23 |  141.017    | 10.8088  |  9.69977 | 12.065   |
| client         |             672 | 7_days          | seasonal_naive_1w |  259200 |                 242 |             258958 |   586.186 |  2374.23 |  141.017    | 10.8088  |  9.69977 | 12.065   |
| client         |             672 | 7_days          | rolling_mean_1w   |  259200 |                 242 |             258958 |  1561.69  |  4919.83 |  198.459    | 42.2607  | 30.2144  | 32.143   |
| client         |             672 | 7_days          | rolling_mean_1d   |  259200 |                 242 |             258958 |  1572.73  |  4918.77 |  153.971    | 42.0653  | 30.3434  | 32.3703  |

## Modeling implications

1. Later feature-based models should beat the best seasonal baseline at each horizon, not only the last-value baseline.
2. If a later model improves MAE but worsens WAPE on clients, inspect whether large aggregate loads are dominating training.
3. Use saved baseline predictions for residual diagnostics and anomaly-detection comparisons in anomaly-detection stage.

## Generated artifacts

- **baseline_report**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/baseline_model_report.md`
- **baseline_manifest**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/baseline_manifest.json`
- **baseline_metrics**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/baseline_metrics.csv`
- **baseline_metrics_by_series**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/baseline_metrics_by_series.csv`
- **baseline_best_models**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/baseline_best_models.csv`
- **baseline_predictions_sample**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/baseline_predictions_sample.csv`
- **baseline_predictions_parquet**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/data/interim/baselines/baseline_predictions.parquet`
- **baseline_forecast_examples**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/baseline_forecast_examples.png`
