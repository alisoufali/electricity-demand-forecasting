# neural-forecasting stage Neural Forecasting Report

## Purpose

This stage adds a lightweight NeuralForecast track to demonstrate modern deep-learning time-series modeling. It is intentionally selected-series and hourly-resampled so neural dependencies and runtime do not block the portfolio.

## Why this stage is lightweight

The project already has strong leakage-safe baselines and LightGBM models on the 15-minute feature matrix. Neural models are included to demonstrate exposure to NHITS/N-BEATS-style models, not to force a full production neural system.

## Run configuration

- **Models**: nhits
- **Resample frequency**: 1h
- **Resample aggregation**: mean
- **Horizons**: 1, 24, 168 steps
- **Cross-validation windows**: 3
- **Origin stride steps**: 24
- **History days retained**: 240
- **Max client series**: 3
- **Max training steps**: 150
- **Batch size**: 32
- **Windows batch size**: 256

## Leakage and validation contract

- Each neural cross-validation target is after its cutoff/origin timestamp.
- Neural models receive only historical observations before the forecast cutoff.
- Same-grid naive baselines are computed on the exact neural prediction grid.
- Metrics are not directly comparable to LightGBM results if The neural workflow uses hourly resampling.
- WAPE is emphasized because selected-client series can include zeros or near-zero values.

## Neural model metrics

| series_group   |   horizon_steps | horizon_label   | model   |   n_obs |   zero_actual_count |   mape_valid_count |      mae |     rmse |     bias |     mape |    smape |     wape |
|:---------------|----------------:|:----------------|:--------|--------:|--------------------:|-------------------:|---------:|---------:|---------:|---------:|---------:|---------:|
| aggregate      |               1 | 1_hour          | nhits   |       3 |                   0 |                  3 |  3284.38 |  4026.05 | -2703.41 |  2.17397 |  2.2072  |  2.28003 |
| aggregate      |              24 | 24_hours        | nhits   |      72 |                   0 |                 72 | 11517.9  | 21666.8  |  4881.77 |  6.5477  |  5.87953 |  5.93252 |
| aggregate      |             168 | 7_days          | nhits   |     504 |                   0 |                504 | 22139.9  | 37759.5  |  8808.52 | 15.7659  | 12.9706  | 12.0432  |
| client         |               1 | 1_hour          | nhits   |       9 |                   0 |                  9 |  1844.98 |  2780.54 | -1561.55 |  9.5392  | 10.1256  | 12.0817  |
| client         |              24 | 24_hours        | nhits   |     216 |                   0 |                216 |  1848.56 |  2693.67 |   789.83 | 10.2413  |  9.46872 |  9.46368 |
| client         |             168 | 7_days          | nhits   |    1512 |                  69 |               1443 |  3081.11 |  4563.78 |   349.43 | 17.685   | 25.2137  | 16.3385  |

## Comparison against same-grid baselines

| series_group   |   horizon_steps | horizon_label   | model   |   n_obs |   zero_actual_count |   mape_valid_count |   neural_mae |   neural_rmse |     bias |     mape |   neural_smape |   neural_wape | best_baseline_model   |   best_baseline_mae |   best_baseline_rmse |   best_baseline_wape |   best_baseline_smape |   wape_delta_vs_best_baseline |   wape_relative_improvement_pct | beats_best_baseline_by_wape   |
|:---------------|----------------:|:----------------|:--------|--------:|--------------------:|-------------------:|-------------:|--------------:|---------:|---------:|---------------:|--------------:|:----------------------|--------------------:|---------------------:|---------------------:|----------------------:|------------------------------:|--------------------------------:|:------------------------------|
| aggregate      |               1 | 1_hour          | nhits   |       3 |                   0 |                  3 |      3284.38 |       4026.05 | -2703.41 |  2.17397 |        2.2072  |       2.28003 | seasonal_naive_1w     |             9889.48 |             11892    |              6.86532 |               7.6573  |                     -4.58529  |                        66.7892  | True                          |
| aggregate      |              24 | 24_hours        | nhits   |      72 |                   0 |                 72 |     11517.9  |      21666.8  |  4881.77 |  6.5477  |        5.87953 |       5.93252 | seasonal_naive_1w     |             5008.4  |              6292    |              2.57967 |               2.75788 |                      3.35285  |                      -129.972   | False                         |
| aggregate      |             168 | 7_days          | nhits   |     504 |                   0 |                504 |     22139.9  |      37759.5  |  8808.52 | 15.7659  |       12.9706  |      12.0432  | seasonal_naive_1w     |            18707.7  |             38416.7  |             10.1762  |              11.0016  |                      1.867    |                       -18.3467  | False                         |
| client         |               1 | 1_hour          | nhits   |       9 |                   0 |                  9 |      1844.98 |       2780.54 | -1561.55 |  9.5392  |       10.1256  |      12.0817  | seasonal_naive_1d     |             1749.12 |              2556.06 |             11.454   |              13.9439  |                      0.627711 |                        -5.48027 | False                         |
| client         |              24 | 24_hours        | nhits   |     216 |                   0 |                216 |      1848.56 |       2693.67 |   789.83 | 10.2413  |        9.46872 |       9.46368 | seasonal_naive_1w     |             1592.85 |              3010.83 |              8.15457 |               6.73429 |                      1.30912  |                       -16.0538  | False                         |
| client         |             168 | 7_days          | nhits   |    1512 |                  69 |               1443 |      3081.11 |       4563.78 |   349.43 | 17.685   |       25.2137  |      16.3385  | seasonal_naive_1w     |             2166.66 |              4460.2  |             11.4894  |              16.4155  |                      4.84913  |                       -42.2052  | False                         |

## Same-grid baseline metrics

| series_group   |   horizon_steps | horizon_label   | model             |   n_obs |   zero_actual_count |   mape_valid_count |      mae |     rmse |       bias |     mape |    smape |     wape |
|:---------------|----------------:|:----------------|:------------------|--------:|--------------------:|-------------------:|---------:|---------:|-----------:|---------:|---------:|---------:|
| aggregate      |               1 | 1_hour          | seasonal_naive_1w |       3 |                   0 |                  3 |  9889.48 | 11892    |  -2111.95  |  7.34754 |  7.6573  |  6.86532 |
| aggregate      |               1 | 1_hour          | seasonal_naive_1d |       3 |                   0 |                  3 | 12240.8  | 17107.8  |   8137.36  |  9.44586 |  8.6606  |  8.49763 |
| aggregate      |               1 | 1_hour          | last_value        |       3 |                   0 |                  3 | 22123.3  | 25471    |  22123.3   | 14.5903  | 13.3396  | 15.3581  |
| aggregate      |              24 | 24_hours        | seasonal_naive_1w |      72 |                   0 |                 72 |  5008.4  |  6292    |   2580.58  |  2.77032 |  2.75788 |  2.57967 |
| aggregate      |              24 | 24_hours        | seasonal_naive_1d |      72 |                   0 |                 72 | 10276.8  | 21239.9  |   5758.32  |  6.018   |  5.3354  |  5.29324 |
| aggregate      |              24 | 24_hours        | last_value        |      72 |                   0 |                 72 | 58095.5  | 68326.2  | -41961.7   | 27.5659  | 31.4374  | 29.9232  |
| aggregate      |             168 | 7_days          | seasonal_naive_1w |     504 |                   0 |                504 | 18707.7  | 38416.7  |  17846     | 14.4759  | 11.0016  | 10.1762  |
| aggregate      |             168 | 7_days          | seasonal_naive_1d |     504 |                   0 |                504 | 23655.7  | 41504.6  |  12891.4   | 16.5616  | 13.4897  | 12.8677  |
| aggregate      |             168 | 7_days          | last_value        |     504 |                   0 |                504 | 63881.3  | 76463.7  | -41900.2   | 32.9713  | 37.42    | 34.7487  |
| client         |               1 | 1_hour          | seasonal_naive_1d |       9 |                   0 |                  9 |  1749.12 |  2556.06 |    129.444 | 15.8498  | 13.9439  | 11.454   |
| client         |               1 | 1_hour          | last_value        |       9 |                   0 |                  9 |  2328.13 |  3710.46 |   2328.13  | 12.4611  | 11.2488  | 15.2456  |
| client         |               1 | 1_hour          | seasonal_naive_1w |       9 |                   0 |                  9 |  2999.14 |  5232.2  |  -1330.16  | 20.9596  | 27.1285  | 19.6397  |
| client         |              24 | 24_hours        | seasonal_naive_1w |     216 |                   0 |                216 |  1592.85 |  3010.83 |    683.986 |  6.91032 |  6.73429 |  8.15457 |
| client         |              24 | 24_hours        | seasonal_naive_1d |     216 |                   0 |                216 |  1683.23 |  2550.05 |    626.88  | 10.3451  |  9.46922 |  8.61729 |
| client         |              24 | 24_hours        | last_value        |     216 |                   0 |                216 |  7681.8  |  9963.66 |  -4132.93  | 39.0918  | 39.5268  | 39.3269  |
| client         |             168 | 7_days          | seasonal_naive_1w |    1512 |                  69 |               1443 |  2166.66 |  4460.2  |   1632.93  |  9.53977 | 16.4155  | 11.4894  |
| client         |             168 | 7_days          | seasonal_naive_1d |    1512 |                  69 |               1443 |  3013.8  |  5312.4  |   1359.22  | 14.7634  | 21.5899  | 15.9816  |
| client         |             168 | 7_days          | last_value        |    1512 |                  69 |               1443 |  8696.46 | 11847.9  |  -4917.3   | 45.167   | 59.3067  | 46.1156  |

## Per-series metric preview

| series_group   | unique_id       |   horizon_steps | horizon_label   | model   |   n_obs |   zero_actual_count |   mape_valid_count |       mae |      rmse |       bias |     mape |    smape |     wape |
|:---------------|:----------------|----------------:|:----------------|:--------|--------:|--------------------:|-------------------:|----------:|----------:|-----------:|---------:|---------:|---------:|
| aggregate      | aggregate_total |               1 | 1_hour          | nhits   |       3 |                   0 |                  3 |  3284.38  |  4026.05  | -2703.41   |  2.17397 |  2.2072  |  2.28003 |
| aggregate      | aggregate_total |              24 | 24_hours        | nhits   |      72 |                   0 |                 72 | 11517.9   | 21666.8   |  4881.77   |  6.5477  |  5.87953 |  5.93252 |
| aggregate      | aggregate_total |             168 | 7_days          | nhits   |     504 |                   0 |                504 | 22139.9   | 37759.5   |  8808.52   | 15.7659  | 12.9706  | 12.0432  |
| client         | MT_196          |               1 | 1_hour          | nhits   |       3 |                   0 |                  3 |   901.66  |   922.543 |  -389.468  |  7.16459 |  7.2036  |  6.97684 |
| client         | MT_196          |              24 | 24_hours        | nhits   |      72 |                   0 |                 72 |  1935.86  |  2816.48  |   403.168  | 13.3074  | 11.7327  | 11.1784  |
| client         | MT_196          |             168 | 7_days          | nhits   |     504 |                   0 |                504 |  2444.9   |  3680.34  |  1248.18   | 19.4628  | 15.7195  | 14.8158  |
| client         | MT_279          |               1 | 1_hour          | nhits   |       3 |                   0 |                  3 |   380.2   |   396.218 |   -42.1153 |  5.01925 |  4.98138 |  4.92882 |
| client         | MT_279          |              24 | 24_hours        | nhits   |      72 |                   0 |                 72 |   735.704 |   981.178 |   -29.2899 |  7.52144 |  7.35396 |  6.8083  |
| client         | MT_279          |             168 | 7_days          | nhits   |     504 |                  69 |                435 |  2777.96  |  4278.26  |   267.462  | 17.584   | 44.0222  | 29.5945  |
| client         | MT_362          |               1 | 1_hour          | nhits   |       3 |                   0 |                  3 |  4253.07  |  4710.22  | -4253.07   | 16.4338  | 18.1919  | 16.894   |
| client         | MT_362          |              24 | 24_hours        | nhits   |      72 |                   0 |                 72 |  2874.11  |  3587.79  |  1995.61   |  9.89504 |  9.31947 |  9.43082 |
| client         | MT_362          |             168 | 7_days          | nhits   |     504 |                   0 |                504 |  4020.47  |  5534.95  |  -467.349  | 15.9945  | 15.8994  | 13.1023  |

## Training summary

|   horizon_steps | horizon_label   | models   |   input_size |   n_windows |   origin_stride_steps |   series_count |   training_rows_available |   prediction_rows |   max_steps | accelerator   |   devices |
|----------------:|:----------------|:---------|-------------:|------------:|----------------------:|---------------:|--------------------------:|------------------:|------------:|:--------------|----------:|
|               1 | 1_hour          | nhits    |           24 |           3 |                    24 |              4 |                     23044 |                12 |         150 | cpu           |         1 |
|              24 | 24_hours        | nhits    |           48 |           3 |                    24 |              4 |                     23044 |               288 |         150 | cpu           |         1 |
|             168 | 7_days          | nhits    |          336 |           3 |                    24 |              4 |                     23044 |              2016 |         150 | cpu           |         1 |

## Interpretation notes

1. Treat this as a deep-learning demonstration track. LightGBM remains the main practical high-frequency model unless neural results clearly justify more work.
2. If neural models underperform seasonal baselines, report it honestly; neural models often need more tuning, covariates, and runtime budget.
3. The hourly resampling choice keeps the experiment robust and affordable, but it changes the exact metric scale compared with native 15-minute models.
4. Future improvements could add calendar covariates, weather, holidays, and larger training budgets before considering a production neural model.

## Generated artifacts

- **full_predictions**: `data/interim/neural/neural_predictions.parquet`
- **metrics**: `reports/tables/neural_model_metrics.csv`
- **metrics_by_series**: `reports/tables/neural_model_metrics_by_series.csv`
- **internal_baseline_metrics**: `reports/tables/neural_internal_baseline_metrics.csv`
- **baseline_comparison**: `reports/tables/neural_baseline_comparison.csv`
- **training_summary**: `reports/tables/neural_training_summary.csv`
- **prediction_sample**: `reports/tables/neural_model_predictions.csv`
- **forecast_examples**: `reports/figures/neural_forecast_examples.png`
- **report**: `reports/neural_model_report.md`
- **manifest**: `reports/neural_model_manifest.json`
