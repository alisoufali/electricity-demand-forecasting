# statistical-modeling stage Classical Statistical Forecasting Report

## Purpose

This stage evaluates selected-series statistical forecasting models on a lower-frequency version of the smart-meter panel. The goal is not to replace the Stage 7 LightGBM model; it is to demonstrate classical ARIMA/SARIMA-style and Prophet-style forecasting knowledge in a controlled, reproducible, leakage-safe way.

## Why this stage is selected-series only

ARIMA/SARIMA and Prophet are informative but computationally expensive on a 15-minute, multi-client panel. This stage therefore models the aggregate series and a small ranked client subset, using sparse rolling forecast origins.

## Run configuration

- **Models**: sarimax, ets
- **Resample frequency**: 1h
- **Resample aggregation**: mean
- **Horizons**: 1, 24, 168 steps
- **Evaluation days**: 30
- **Train window days**: 180
- **Origin stride steps**: 24
- **Max client series**: 3
- **SARIMAX order**: [1, 0, 0]
- **SARIMAX seasonal order**: [1, 0, 0, 24]

## Leakage and validation contract

- Statistical models are fit only on observations available before the forecast origin.
- SARIMAX uses rolling state updates without refitting on future target values.
- Prophet, when enabled, uses sparse rolling refits using history up to each origin.
- Baseline comparisons are computed on the same sparse origin/target grid.
- Metrics are not directly comparable to LightGBM results if the resampling frequency differs.

## Model metrics

| series_group   |   horizon_steps | horizon_label   | model   |   n_obs |   zero_actual_count |   mape_valid_count |      mae |     rmse |       bias |     mape |    smape |     wape |
|:---------------|----------------:|:----------------|:--------|--------:|--------------------:|-------------------:|---------:|---------:|-----------:|---------:|---------:|---------:|
| aggregate      |               1 | 1_hour          | sarimax |      30 |                   0 |                 30 |  2507.05 |  3257.15 |   165.226  |  2.07698 |  2.08626 |  1.99299 |
| aggregate      |               1 | 1_hour          | ets     |      30 |                   0 |                 30 | 19394.8  | 21067.1  | 19394.8    | 16.011   | 14.5273  | 15.418   |
| aggregate      |              24 | 24_hours        | sarimax |      30 |                   0 |                 30 |  8770.09 | 13729.6  |  -407.826  |  6.40513 |  6.2248  |  5.92793 |
| aggregate      |              24 | 24_hours        | ets     |      30 |                   0 |                 30 | 32065.4  | 34226.7  | 32065.4    | 22.6209  | 19.8676  | 21.6738  |
| aggregate      |             168 | 7_days          | sarimax |      24 |                   0 |                 24 | 13185.5  | 15655.7  | -8409.33   |  9.27403 |  9.42188 |  8.8685  |
| aggregate      |             168 | 7_days          | ets     |      24 |                   0 |                 24 | 31332.2  | 33988.7  | 31332.2    | 22.2257  | 19.4446  | 21.0738  |
| client         |               1 | 1_hour          | sarimax |      90 |                   1 |                 89 |  1302.63 |  2220.49 |    37.6061 | 11.1294  | 13.3566  | 11.5802  |
| client         |               1 | 1_hour          | ets     |      90 |                   1 |                 89 |  2811.7  |  4003.66 |  2262.06   | 24.2205  | 22.1808  | 24.9956  |
| client         |              24 | 24_hours        | sarimax |      90 |                   0 |                 90 |  1691.64 |  2432.99 |  -476.289  | 15.0817  | 13.4769  | 11.3163  |
| client         |              24 | 24_hours        | ets     |      90 |                   0 |                 90 |  3561.42 |  4380.42 |  3546.24   | 30.0499  | 22.984   | 23.8242  |
| client         |             168 | 7_days          | ets     |      72 |                   0 |                 72 |  3351.47 |  4228.68 |  3332.49   | 29.4409  | 21.8201  | 22.1037  |
| client         |             168 | 7_days          | sarimax |      72 |                   0 |                 72 |  3654.47 |  4538.8  | -3316.48   | 25.9947  | 28.2393  | 24.102   |

## Comparison against sparse classical baselines

| series_group   |   horizon_steps | horizon_label   | model   |   n_obs |   zero_actual_count |   mape_valid_count |      mae |     rmse |       bias |     mape |    smape |     wape | best_sparse_baseline_model   |   best_sparse_baseline_mae |   best_sparse_baseline_rmse |   best_sparse_baseline_wape |   best_sparse_baseline_smape |   wape_delta_vs_sparse_baseline |   wape_relative_improvement_pct | beats_sparse_baseline_by_wape   |
|:---------------|----------------:|:----------------|:--------|--------:|--------------------:|-------------------:|---------:|---------:|-----------:|---------:|---------:|---------:|:-----------------------------|---------------------------:|----------------------------:|----------------------------:|-----------------------------:|--------------------------------:|--------------------------------:|:--------------------------------|
| aggregate      |               1 | 1_hour          | sarimax |      30 |                   0 |                 30 |  2507.05 |  3257.15 |   165.226  |  2.07698 |  2.08626 |  1.99299 | seasonal_naive_1w            |                   4781.11  |                     7843.64 |                     3.80077 |                      3.91404 |                        -1.80778 |                         47.5635 | True                            |
| aggregate      |               1 | 1_hour          | ets     |      30 |                   0 |                 30 | 19394.8  | 21067.1  | 19394.8    | 16.011   | 14.5273  | 15.418   | seasonal_naive_1w            |                   4781.11  |                     7843.64 |                     3.80077 |                      3.91404 |                        11.6172  |                       -305.655  | False                           |
| aggregate      |              24 | 24_hours        | sarimax |      30 |                   0 |                 30 |  8770.09 | 13729.6  |  -407.826  |  6.40513 |  6.2248  |  5.92793 | seasonal_naive_1w            |                   7670.13  |                    12077.7  |                     5.18444 |                      5.41097 |                         0.74349 |                        -14.3408 | False                           |
| aggregate      |              24 | 24_hours        | ets     |      30 |                   0 |                 30 | 32065.4  | 34226.7  | 32065.4    | 22.6209  | 19.8676  | 21.6738  | seasonal_naive_1w            |                   7670.13  |                    12077.7  |                     5.18444 |                      5.41097 |                        16.4894  |                       -318.055  | False                           |
| aggregate      |             168 | 7_days          | sarimax |      24 |                   0 |                 24 | 13185.5  | 15655.7  | -8409.33   |  9.27403 |  9.42188 |  8.8685  | last_value                   |                   9112.23  |                    13458.7  |                     6.12882 |                      6.43522 |                         2.73967 |                        -44.7015 | False                           |
| aggregate      |             168 | 7_days          | ets     |      24 |                   0 |                 24 | 31332.2  | 33988.7  | 31332.2    | 22.2257  | 19.4446  | 21.0738  | last_value                   |                   9112.23  |                    13458.7  |                     6.12882 |                      6.43522 |                        14.945   |                       -243.847  | False                           |
| client         |               1 | 1_hour          | sarimax |      90 |                   1 |                 89 |  1302.63 |  2220.49 |    37.6061 | 11.1294  | 13.3566  | 11.5802  | seasonal_naive_1w            |                    859.315 |                     1568.01 |                     7.63919 |                      8.48226 |                         3.94102 |                        -51.5894 | False                           |
| client         |               1 | 1_hour          | ets     |      90 |                   1 |                 89 |  2811.7  |  4003.66 |  2262.06   | 24.2205  | 22.1808  | 24.9956  | seasonal_naive_1w            |                    859.315 |                     1568.01 |                     7.63919 |                      8.48226 |                        17.3564  |                       -227.202  | False                           |
| client         |              24 | 24_hours        | sarimax |      90 |                   0 |                 90 |  1691.64 |  2432.99 |  -476.289  | 15.0817  | 13.4769  | 11.3163  | seasonal_naive_1w            |                   1164.16  |                     2307.67 |                     7.78766 |                      9.07583 |                         3.52861 |                        -45.3103 | False                           |
| client         |              24 | 24_hours        | ets     |      90 |                   0 |                 90 |  3561.42 |  4380.42 |  3546.24   | 30.0499  | 22.984   | 23.8242  | seasonal_naive_1w            |                   1164.16  |                     2307.67 |                     7.78766 |                      9.07583 |                        16.0366  |                       -205.923  | False                           |
| client         |             168 | 7_days          | ets     |      72 |                   0 |                 72 |  3351.47 |  4228.68 |  3332.49   | 29.4409  | 21.8201  | 22.1037  | last_value                   |                   1335.14  |                     2556.17 |                     8.80557 |                     10.557   |                        13.2981  |                       -151.019  | False                           |
| client         |             168 | 7_days          | sarimax |      72 |                   0 |                 72 |  3654.47 |  4538.8  | -3316.48   | 25.9947  | 28.2393  | 24.102   | last_value                   |                   1335.14  |                     2556.17 |                     8.80557 |                     10.557   |                        15.2965  |                       -173.713  | False                           |

## Sparse internal baseline metrics

| series_group   |   horizon_steps | horizon_label   | model             |   n_obs |   zero_actual_count |   mape_valid_count |       mae |     rmse |        bias |     mape |    smape |     wape |
|:---------------|----------------:|:----------------|:------------------|--------:|--------------------:|-------------------:|----------:|---------:|------------:|---------:|---------:|---------:|
| aggregate      |               1 | 1_hour          | seasonal_naive_1w |      30 |                   0 |                 30 |  4781.11  |  7843.64 |  1276.98    |  4.11208 |  3.91404 |  3.80077 |
| aggregate      |               1 | 1_hour          | seasonal_naive_1d |      30 |                   0 |                 30 |  7174.59  |  9638.24 |  -144.659   |  5.99808 |  5.93897 |  5.70347 |
| aggregate      |               1 | 1_hour          | last_value        |      30 |                   0 |                 30 | 22963.4   | 23523.3  | 22963.4     | 18.2272  | 16.6489  | 18.2549  |
| aggregate      |              24 | 24_hours        | seasonal_naive_1w |      30 |                   0 |                 30 |  7670.13  | 12077.7  |     9.25406 |  5.64765 |  5.41097 |  5.18444 |
| aggregate      |              24 | 24_hours        | last_value        |      30 |                   0 |                 30 |  8791.21  | 13796.8  |   811.672   |  6.44562 |  6.21109 |  5.94221 |
| aggregate      |              24 | 24_hours        | seasonal_naive_1d |      30 |                   0 |                 30 |  8791.21  | 13796.8  |   811.672   |  6.44562 |  6.21109 |  5.94221 |
| aggregate      |             168 | 7_days          | last_value        |      24 |                   0 |                 24 |  9112.23  | 13458.7  |   -50.9258  |  6.73167 |  6.43522 |  6.12882 |
| aggregate      |             168 | 7_days          | seasonal_naive_1w |      24 |                   0 |                 24 |  9112.23  | 13458.7  |   -50.9258  |  6.73167 |  6.43522 |  6.12882 |
| aggregate      |             168 | 7_days          | seasonal_naive_1d |      24 |                   0 |                 24 | 10030.1   | 15233.2  |   761.499   |  7.40132 |  7.10834 |  6.74615 |
| client         |               1 | 1_hour          | seasonal_naive_1w |      90 |                   1 |                 89 |   859.315 |  1568.01 |    60.0556  |  6.28437 |  8.48226 |  7.63919 |
| client         |               1 | 1_hour          | seasonal_naive_1d |      90 |                   1 |                 89 |  1841.23  |  3151.54 |   -11.4931  | 15.6434  | 17.9873  | 16.3683  |
| client         |               1 | 1_hour          | last_value        |      90 |                   1 |                 89 |  3816.1   |  5328.32 |  3714.1     | 30.7518  | 26.2166  | 33.9247  |
| client         |              24 | 24_hours        | seasonal_naive_1w |      90 |                   0 |                 90 |  1164.16  |  2307.67 |  -228.125   | 10.5943  |  9.07583 |  7.78766 |
| client         |              24 | 24_hours        | last_value        |      90 |                   0 |                 90 |  1525.29  |  2396.51 |    14.1134  | 14.2735  | 12.28    | 10.2035  |
| client         |              24 | 24_hours        | seasonal_naive_1d |      90 |                   0 |                 90 |  1525.29  |  2396.51 |    14.1134  | 14.2735  | 12.28    | 10.2035  |
| client         |             168 | 7_days          | last_value        |      72 |                   0 |                 72 |  1335.14  |  2556.17 |  -296.933   | 12.4376  | 10.557   |  8.80557 |
| client         |             168 | 7_days          | seasonal_naive_1w |      72 |                   0 |                 72 |  1335.14  |  2556.17 |  -296.933   | 12.4376  | 10.557   |  8.80557 |
| client         |             168 | 7_days          | seasonal_naive_1d |      72 |                   0 |                 72 |  1631.5   |  2524.37 |   -34.3692  | 15.8852  | 13.4809  | 10.7601  |

## Per-series metric preview

| series_group   | unique_id       |   horizon_steps | horizon_label   | model   |   n_obs |   zero_actual_count |   mape_valid_count |       mae |     rmse |        bias |     mape |    smape |     wape |
|:---------------|:----------------|----------------:|:----------------|:--------|--------:|--------------------:|-------------------:|----------:|---------:|------------:|---------:|---------:|---------:|
| aggregate      | aggregate_total |               1 | 1_hour          | sarimax |      30 |                   0 |                 30 |  2507.05  |  3257.15 |   165.226   |  2.07698 |  2.08626 |  1.99299 |
| aggregate      | aggregate_total |               1 | 1_hour          | ets     |      30 |                   0 |                 30 | 19394.8   | 21067.1  | 19394.8     | 16.011   | 14.5273  | 15.418   |
| aggregate      | aggregate_total |              24 | 24_hours        | sarimax |      30 |                   0 |                 30 |  8770.09  | 13729.6  |  -407.826   |  6.40513 |  6.2248  |  5.92793 |
| aggregate      | aggregate_total |              24 | 24_hours        | ets     |      30 |                   0 |                 30 | 32065.4   | 34226.7  | 32065.4     | 22.6209  | 19.8676  | 21.6738  |
| aggregate      | aggregate_total |             168 | 7_days          | sarimax |      24 |                   0 |                 24 | 13185.5   | 15655.7  | -8409.33    |  9.27403 |  9.42188 |  8.8685  |
| aggregate      | aggregate_total |             168 | 7_days          | ets     |      24 |                   0 |                 24 | 31332.2   | 33988.7  | 31332.2     | 22.2257  | 19.4446  | 21.0738  |
| client         | MT_196          |               1 | 1_hour          | sarimax |      30 |                   0 |                 30 |   841.439 |  1103.78 |    63.0965  |  7.79502 |  7.63268 |  7.53504 |
| client         | MT_196          |               1 | 1_hour          | ets     |      30 |                   0 |                 30 |  1212.44  |  1396.1  |   553.167   | 11.5071  | 10.8504  | 10.8573  |
| client         | MT_196          |              24 | 24_hours        | sarimax |      30 |                   0 |                 30 |  1545.04  |  1909.78 |  -656.007   | 11.669   | 11.6453  | 11.3806  |
| client         | MT_196          |              24 | 24_hours        | ets     |      30 |                   0 |                 30 |  2869.56  |  3295.04 |  2824.01    | 23.1177  | 19.8318  | 21.137   |
| client         | MT_196          |             168 | 7_days          | ets     |      24 |                   0 |                 24 |  2435.29  |  2871.92 |  2378.35    | 19.1132  | 16.6146  | 17.368   |
| client         | MT_196          |             168 | 7_days          | sarimax |      24 |                   0 |                 24 |  5138.71  |  5359.13 | -5138.71    | 36.0435  | 44.6435  | 36.6483  |
| client         | MT_279          |               1 | 1_hour          | sarimax |      30 |                   1 |                 29 |   819.593 |  1321.5  |    -3.70396 | 10.1923  | 17.4926  | 11.5299  |
| client         | MT_279          |               1 | 1_hour          | ets     |      30 |                   1 |                 29 |  1386.96  |  1969.47 |  1214.87    | 16.5619  | 21.1858  | 19.5115  |
| client         | MT_279          |              24 | 24_hours        | sarimax |      30 |                   0 |                 30 |  1133.69  |  1643.18 |   -11.8721  | 22.7363  | 18.1133  | 15.3008  |
| client         | MT_279          |              24 | 24_hours        | ets     |      30 |                   0 |                 30 |  2169.9   |  2531.08 |  2169.9     | 41.0322  | 27.2568  | 29.2859  |
| client         | MT_279          |             168 | 7_days          | sarimax |      24 |                   0 |                 24 |   980.265 |  1593.22 |  -475.305   | 21.6846  | 17.5014  | 13.2465  |
| client         | MT_279          |             168 | 7_days          | ets     |      24 |                   0 |                 24 |  2179.1   |  2613.29 |  2179.1     | 44.0314  | 27.7744  | 29.4467  |
| client         | MT_362          |               1 | 1_hour          | sarimax |      30 |                   0 |                 30 |  2246.86  |  3439.04 |    53.4257  | 15.3697  | 14.9444  | 14.5232  |
| client         | MT_362          |               1 | 1_hour          | ets     |      30 |                   0 |                 30 |  5835.69  |  6500.77 |  5018.15    | 44.3373  | 34.5063  | 37.7206  |
| client         | MT_362          |              24 | 24_hours        | sarimax |      30 |                   0 |                 30 |  2396.19  |  3378.02 |  -760.987   | 10.8398  | 10.6721  | 10.0424  |
| client         | MT_362          |              24 | 24_hours        | ets     |      30 |                   0 |                 30 |  5644.8   |  6348.27 |  5644.8     | 26       | 21.8634  | 23.6572  |
| client         | MT_362          |             168 | 7_days          | sarimax |      24 |                   0 |                 24 |  4844.43  |  5526.63 | -4335.41    | 20.256   | 22.573   | 20.1301  |
| client         | MT_362          |             168 | 7_days          | ets     |      24 |                   0 |                 24 |  5440.01  |  6210.32 |  5440.01    | 25.1779  | 21.0711  | 22.6049  |

## Training summary

| unique_id       | series_group   | model   |   train_rows |   prediction_rows | order     | seasonal_order      |     aic |     bic |
|:----------------|:---------------|:--------|-------------:|------------------:|:----------|:--------------------|--------:|--------:|
| MT_196          | client         | sarimax |         4320 |                84 | (1, 0, 0) | (1, 0, 0, 24)       | 74953.4 | 74972.5 |
| MT_196          | client         | ets     |         4320 |                84 | nan       | seasonal_periods=24 | 63012.4 | 63178   |
| MT_279          | client         | sarimax |         4320 |                84 | (1, 0, 0) | (1, 0, 0, 24)       | 69351.1 | 69370.2 |
| MT_279          | client         | ets     |         4320 |                84 | nan       | seasonal_periods=24 | 55624.3 | 55790   |
| MT_362          | client         | sarimax |         4320 |                84 | (1, 0, 0) | (1, 0, 0, 24)       | 90829.8 | 90848.9 |
| MT_362          | client         | ets     |         4320 |                84 | nan       | seasonal_periods=24 | 74880.3 | 75045.9 |
| aggregate_total | aggregate      | sarimax |         4320 |                84 | (1, 0, 0) | (1, 0, 0, 24)       | 96100.4 | 96119.5 |
| aggregate_total | aggregate      | ets     |         4320 |                84 | nan       | seasonal_periods=24 | 77381.9 | 77547.5 |

## Interpretation notes

1. Treat these models as a statistical-methodology track. LightGBM remains the main practical supervised model from LightGBM stage.
2. Use WAPE as the primary percentage-style metric because some client series have zeros or near-zero values.
3. If classical models underperform seasonal naive baselines, that is useful evidence that electricity load seasonality is already very strong.
4. Prophet is optional and dependency-gated. If enabled, document runtime and any install constraints in the final project report.

## Generated artifacts

- **statistical_report**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/statistical_model_report.md`
- **statistical_manifest**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/statistical_model_manifest.json`
- **statistical_metrics**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/statistical_model_metrics.csv`
- **statistical_metrics_by_series**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/statistical_model_metrics_by_series.csv`
- **statistical_internal_baseline_metrics**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/statistical_internal_baseline_metrics.csv`
- **statistical_baseline_comparison**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/statistical_baseline_comparison.csv`
- **statistical_training_summary**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/statistical_training_summary.csv`
- **statistical_model_predictions**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/statistical_model_predictions.csv`
- **statistical_predictions_parquet**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/data/interim/statistical/statistical_predictions.parquet`
- **statistical_forecast_examples**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/statistical_forecast_examples.png`
