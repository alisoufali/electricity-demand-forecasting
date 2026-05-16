# LightGBM Forecasting Report

## Purpose

This report evaluates supervised LightGBM forecasting models trained on the leakage-safe feature matrix. Models are trained separately by series group and horizon so aggregate demand and individual smart-meter clients do not need to share a single scale-sensitive regressor.

## Leakage and validation contract

- Features are computed at `origin_ds`; labels are future values at `target_ds`.
- Train/evaluation assignment comes from feature-engineering stage and is based on `target_ds`.
- Early stopping uses the final chronological slice of the training split, not the evaluation split.
- Evaluation metrics are computed only on rows where `split == evaluation`.
- Baseline comparison uses `baseline_metrics.csv` where available.

## Run configuration

- **Model name**: lightgbm_global_by_group
- **Horizons**: 4, 96, 672 steps
- **Series groups**: aggregate, client
- **Validation fraction**: 0.1
- **Max train rows per model**: 1000000
- **Max validation rows per model**: 200000
- **Random seed**: 42

## Metrics by series group and horizon

| series_group   |   horizon_steps | horizon_label   | model                    |   n_obs |   zero_actual_count |   mape_valid_count |       mae |     rmse |       bias |     mape |    smape |     wape |
|:---------------|----------------:|:----------------|:-------------------------|--------:|--------------------:|-------------------:|----------:|---------:|-----------:|---------:|---------:|---------:|
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group |    8640 |                   0 |               8640 |  5454.41  |  8369.78 |   -19.7939 |  2.65426 |  2.6528  |  2.58117 |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group |    8640 |                   0 |               8640 |  8380.66  | 13255.2  | -1056.52   |  4.09722 |  4.00446 |  3.96596 |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group |    8640 |                   0 |               8640 | 11471.1   | 18823.9  |  -295.099  |  5.37995 |  5.21433 |  5.42842 |
| client         |               4 | 1_hour          | lightgbm_global_by_group |  259200 |                 242 |             258958 |   419.369 |  1343.39 |    19.714  | 11.3456  | 10.0395  |  8.63153 |
| client         |              96 | 24_hours        | lightgbm_global_by_group |  259200 |                 242 |             258958 |   467.606 |  1512.38 |    10.0746 | 11.2821  |  9.75576 |  9.62436 |
| client         |             672 | 7_days          | lightgbm_global_by_group |  259200 |                 242 |             258958 |   528.401 |  1898.2  |    41.8812 | 12.836   | 11.0336  | 10.8757  |

## Comparison against best baseline

| series_group   |   horizon_steps | horizon_label   | model                    |   n_obs |   zero_actual_count |   mape_valid_count |    ml_mae |   ml_rmse |       bias |     mape |   ml_smape |   ml_wape | best_baseline_model   |   best_baseline_mae |   best_baseline_rmse |   best_baseline_wape |   best_baseline_smape |   wape_delta_vs_best_baseline |   wape_relative_improvement_pct | beats_best_baseline_by_wape   |
|:---------------|----------------:|:----------------|:-------------------------|--------:|--------------------:|-------------------:|----------:|----------:|-----------:|---------:|-----------:|----------:|:----------------------|--------------------:|---------------------:|---------------------:|----------------------:|------------------------------:|--------------------------------:|:------------------------------|
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group |    8640 |                   0 |               8640 |  5454.41  |   8369.78 |   -19.7939 |  2.65426 |    2.6528  |   2.58117 | seasonal_naive_1d     |           10070.6   |             18251.9  |              4.76567 |               4.99152 |                     -2.1845   |                        45.8382  | True                          |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group |    8640 |                   0 |               8640 |  8380.66  |  13255.2  | -1056.52   |  4.09722 |    4.00446 |   3.96596 | last_value            |           10070.6   |             18251.9  |              4.76567 |               4.99152 |                     -0.799716 |                        16.7808  | True                          |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group |    8640 |                   0 |               8640 | 11471.1   |  18823.9  |  -295.099  |  5.37995 |    5.21433 |   5.42842 | last_value            |           13248.5   |             21793.9  |              6.26955 |               5.85213 |                     -0.841128 |                        13.4161  | True                          |
| client         |               4 | 1_hour          | lightgbm_global_by_group |  259200 |                 242 |             258958 |   419.369 |   1343.39 |    19.714  | 11.3456  |   10.0395  |   8.63153 | seasonal_naive_1d     |             508.862 |              1706.52 |             10.4735  |               9.6853  |                     -1.84197  |                        17.5869  | True                          |
| client         |              96 | 24_hours        | lightgbm_global_by_group |  259200 |                 242 |             258958 |   467.606 |   1512.38 |    10.0746 | 11.2821  |    9.75576 |   9.62436 | last_value            |             508.862 |              1706.52 |             10.4735  |               9.6853  |                     -0.849137 |                         8.10748 | True                          |
| client         |             672 | 7_days          | lightgbm_global_by_group |  259200 |                 242 |             258958 |   528.401 |   1898.2  |    41.8812 | 12.836   |   11.0336  |  10.8757  | last_value            |             586.186 |              2374.23 |             12.065   |               9.69977 |                     -1.18935  |                         9.85786 | True                          |

## Training summary

| series_group   |   horizon_steps | horizon_label   | model                    |   fit_rows_available |   validation_rows_available |   evaluation_rows |   fit_rows_used |   validation_rows_used |   series_count |   best_iteration |
|:---------------|----------------:|:----------------|:-------------------------|---------------------:|----------------------------:|------------------:|----------------:|-----------------------:|---------------:|-----------------:|
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group |               117845 |                       13094 |              8640 |          117845 |                  13094 |              1 |               94 |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group |               117762 |                       13085 |              8640 |          117762 |                  13085 |              1 |               88 |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group |               117244 |                       13027 |              8640 |          117244 |                  13027 |              1 |               62 |
| client         |               4 | 1_hour          | lightgbm_global_by_group |              3535350 |                      392820 |            259200 |         1000000 |                 200000 |             30 |               85 |
| client         |              96 | 24_hours        | lightgbm_global_by_group |              3532860 |                      392550 |            259200 |         1000000 |                 200000 |             30 |               80 |
| client         |             672 | 7_days          | lightgbm_global_by_group |              3517320 |                      390810 |            259200 |         1000000 |                 200000 |             30 |               69 |

## Top feature-importance rows

| series_group   |   horizon_steps | horizon_label   | model                    | feature                 |   importance_split |   importance_gain |   importance_gain_fraction |
|:---------------|----------------:|:----------------|:-------------------------|:------------------------|-------------------:|------------------:|---------------------------:|
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | y_origin                |                837 |       4.48791e+15 |                0.668374    |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | lag_96                  |                170 |       1.07827e+15 |                0.160585    |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | lag_672                 |                 81 |       4.35443e+14 |                0.0648494   |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | origin_quarter_hour_cos |                365 |       1.63516e+14 |                0.024352    |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | lag_1                   |                148 |       1.51434e+14 |                0.0225528   |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | rolling_mean_96         |                378 |       1.01924e+14 |                0.0151794   |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | target_quarter_hour_cos |                296 |       7.20879e+13 |                0.0107359   |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | origin_quarter_hour_sin |                395 |       5.61693e+13 |                0.00836517  |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | rolling_max_96          |                127 |       4.17306e+13 |                0.00621484  |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | origin_quarter_hour     |                507 |       4.06614e+13 |                0.0060556   |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | rolling_std_96          |                240 |       1.61963e+13 |                0.00241208  |
| aggregate      |               4 | 1_hour          | lightgbm_global_by_group | origin_hour             |                139 |       1.10876e+13 |                0.00165125  |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | y_origin                |                658 |       4.62557e+15 |                0.691252    |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | lag_96                  |                309 |       1.10018e+15 |                0.164412    |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | lag_1                   |                124 |       7.91082e+14 |                0.118221    |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | lag_672                 |                284 |       7.73919e+13 |                0.0115656   |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | origin_day_of_year      |                620 |       1.76652e+13 |                0.00263992  |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | rolling_min_4           |                 68 |       8.33069e+12 |                0.00124495  |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | rolling_mean_4          |                 51 |       6.65709e+12 |                0.000994846 |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | rolling_std_96          |                190 |       5.70605e+12 |                0.000852722 |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | origin_day_of_week      |                224 |       4.82042e+12 |                0.000720372 |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | origin_day_of_week_sin  |                224 |       4.23578e+12 |                0.000633002 |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | target_day_of_year      |                181 |       4.00781e+12 |                0.000598934 |
| aggregate      |              96 | 24_hours        | lightgbm_global_by_group | rolling_min_96          |                257 |       3.99641e+12 |                0.00059723  |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | y_origin                |                337 |       4.44218e+15 |                0.670701    |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | lag_1                   |                 61 |       1.04148e+15 |                0.157247    |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | lag_96                  |                172 |       7.81098e+14 |                0.117934    |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | lag_672                 |                228 |       6.29899e+13 |                0.00951051  |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | origin_day_of_year      |                443 |       4.89715e+13 |                0.00739394  |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | target_day_of_year      |                214 |       3.47397e+13 |                0.00524516  |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | target_month_cos        |                 90 |       2.77552e+13 |                0.00419061  |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | rolling_min_4           |                 54 |       2.66745e+13 |                0.00402744  |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | rolling_std_672         |                208 |       1.77023e+13 |                0.00267277  |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | rolling_min_672         |                251 |       1.41933e+13 |                0.00214297  |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | rolling_mean_672        |                194 |       1.38318e+13 |                0.0020884   |
| aggregate      |             672 | 7_days          | lightgbm_global_by_group | rolling_max_672         |                143 |       1.35748e+13 |                0.00204959  |
| client         |               4 | 1_hour          | lightgbm_global_by_group | y_origin                |                509 |       6.09553e+14 |                0.72611     |
| client         |               4 | 1_hour          | lightgbm_global_by_group | lag_672                 |                 94 |       6.3456e+13  |                0.0755898   |
| client         |               4 | 1_hour          | lightgbm_global_by_group | lag_96                  |                117 |       6.2614e+13  |                0.0745869   |
| client         |               4 | 1_hour          | lightgbm_global_by_group | lag_1                   |                 75 |       4.74775e+13 |                0.0565559   |
| client         |               4 | 1_hour          | lightgbm_global_by_group | origin_quarter_hour_cos |                460 |       1.06734e+13 |                0.0127143   |
| client         |               4 | 1_hour          | lightgbm_global_by_group | rolling_mean_96         |                333 |       8.09269e+12 |                0.00964014  |
| client         |               4 | 1_hour          | lightgbm_global_by_group | rolling_max_4           |                 98 |       7.82852e+12 |                0.00932547  |
| client         |               4 | 1_hour          | lightgbm_global_by_group | rolling_std_96          |                273 |       6.2453e+12  |                0.00743951  |
| client         |               4 | 1_hour          | lightgbm_global_by_group | rolling_max_96          |                267 |       5.84661e+12 |                0.00696457  |
| client         |               4 | 1_hour          | lightgbm_global_by_group | origin_quarter_hour     |                304 |       2.23841e+12 |                0.00266643  |
| client         |               4 | 1_hour          | lightgbm_global_by_group | rolling_max_672         |                127 |       2.0007e+12  |                0.00238327  |
| client         |               4 | 1_hour          | lightgbm_global_by_group | lag_4                   |                 84 |       1.93295e+12 |                0.00230257  |
| client         |              96 | 24_hours        | lightgbm_global_by_group | y_origin                |                456 |       5.16159e+14 |                0.604615    |
| client         |              96 | 24_hours        | lightgbm_global_by_group | lag_96                  |                373 |       1.53917e+14 |                0.180294    |
| client         |              96 | 24_hours        | lightgbm_global_by_group | lag_1                   |                 98 |       9.04403e+13 |                0.105939    |
| client         |              96 | 24_hours        | lightgbm_global_by_group | lag_672                 |                328 |       3.72346e+13 |                0.0436156   |
| client         |              96 | 24_hours        | lightgbm_global_by_group | rolling_mean_4          |                110 |       2.76347e+13 |                0.0323706   |
| client         |              96 | 24_hours        | lightgbm_global_by_group | rolling_max_4           |                115 |       1.08069e+13 |                0.012659    |
| client         |              96 | 24_hours        | lightgbm_global_by_group | rolling_min_4           |                 70 |       3.95391e+12 |                0.0046315   |
| client         |              96 | 24_hours        | lightgbm_global_by_group | rolling_std_96          |                 91 |       1.8233e+12  |                0.00213576  |
| client         |              96 | 24_hours        | lightgbm_global_by_group | rolling_max_672         |                127 |       1.66725e+12 |                0.00195298  |
| client         |              96 | 24_hours        | lightgbm_global_by_group | rolling_max_96          |                105 |       1.23564e+12 |                0.0014474   |
| client         |              96 | 24_hours        | lightgbm_global_by_group | origin_day_of_year      |                483 |       1.23381e+12 |                0.00144526  |
| client         |              96 | 24_hours        | lightgbm_global_by_group | rolling_mean_96         |                 71 |       8.64883e+11 |                0.0010131   |
| client         |             672 | 7_days          | lightgbm_global_by_group | y_origin                |                322 |       4.73874e+14 |                0.544631    |
| client         |             672 | 7_days          | lightgbm_global_by_group | lag_96                  |                252 |       1.39653e+14 |                0.160505    |
| client         |             672 | 7_days          | lightgbm_global_by_group | lag_1                   |                 78 |       8.40812e+13 |                0.0966358   |
| client         |             672 | 7_days          | lightgbm_global_by_group | lag_672                 |                320 |       7.61096e+13 |                0.0874739   |
| client         |             672 | 7_days          | lightgbm_global_by_group | rolling_mean_4          |                 61 |       5.90009e+13 |                0.0678106   |
| client         |             672 | 7_days          | lightgbm_global_by_group | origin_day_of_year      |                600 |       5.60068e+12 |                0.00643695  |
| client         |             672 | 7_days          | lightgbm_global_by_group | rolling_min_4           |                 86 |       4.85711e+12 |                0.00558235  |
| client         |             672 | 7_days          | lightgbm_global_by_group | rolling_max_4           |                 30 |       4.01796e+12 |                0.0046179   |
| client         |             672 | 7_days          | lightgbm_global_by_group | rolling_max_672         |                118 |       2.94412e+12 |                0.00338372  |
| client         |             672 | 7_days          | lightgbm_global_by_group | origin_month_cos        |                115 |       2.41846e+12 |                0.00277958  |
| client         |             672 | 7_days          | lightgbm_global_by_group | series_code             |                128 |       2.05715e+12 |                0.00236431  |
| client         |             672 | 7_days          | lightgbm_global_by_group | origin_quarter_hour_cos |                131 |       1.73096e+12 |                0.00198942  |

## Interpretation notes

1. Use WAPE as the primary comparison because individual client series can have zero or near-zero values.
2. If LightGBM does not beat the best seasonal baseline, this is still useful evidence that the seasonal structure is strong.
3. Inspect the feature-importance table to verify that lag and rolling features dominate over pure calendar features.
4. These predictions become useful inputs for residual-based anomaly detection in anomaly-detection stage.

## Generated artifacts

- **ml_report**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/ml_model_report.md`
- **ml_manifest**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/ml_model_manifest.json`
- **ml_metrics**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/ml_model_metrics.csv`
- **ml_metrics_by_series**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/ml_model_metrics_by_series.csv`
- **ml_baseline_comparison**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/ml_baseline_comparison.csv`
- **ml_feature_importance**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/ml_feature_importance.csv`
- **ml_training_summary**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/ml_training_summary.csv`
- **ml_model_predictions**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/ml_model_predictions.csv`
- **ml_predictions_parquet**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/data/interim/ml/ml_predictions.parquet`
- **ml_forecast_examples**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/ml_forecast_examples.png`
