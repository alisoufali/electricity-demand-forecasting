# Final Model Report

Generated: 2026-05-16T18:44:02.749092+00:00

## Practical recommendation

Use the LightGBM supervised forecasting model as the practical project
recommendation. It is evaluated on the native 15-minute supervised
feature matrix and beats the best baseline for every aggregate/client
horizon group.

Recommended native-grid models:

| Series group   | Horizon   | Stage       | Family           | Model                    |   WAPE (%) |       MAE |     RMSE |   Rows | Role                                    |
|:---------------|:----------|:------------|:-----------------|:-------------------------|-----------:|----------:|---------:|-------:|:----------------------------------------|
| aggregate      | 1_hour    | lightgbm_ml | machine_learning | lightgbm_global_by_group |    2.58117 |  5454.41  |  8369.78 |   8640 | recommended practical forecasting model |
| aggregate      | 24_hours  | lightgbm_ml | machine_learning | lightgbm_global_by_group |    3.96596 |  8380.66  | 13255.2  |   8640 | recommended practical forecasting model |
| aggregate      | 7_days    | lightgbm_ml | machine_learning | lightgbm_global_by_group |    5.42842 | 11471.1   | 18823.9  |   8640 | recommended practical forecasting model |
| client         | 1_hour    | lightgbm_ml | machine_learning | lightgbm_global_by_group |    8.63153 |   419.369 |  1343.39 | 259200 | recommended practical forecasting model |
| client         | 24_hours  | lightgbm_ml | machine_learning | lightgbm_global_by_group |    9.62436 |   467.606 |  1512.38 | 259200 | recommended practical forecasting model |
| client         | 7_days    | lightgbm_ml | machine_learning | lightgbm_global_by_group |   10.8757  |   528.401 |  1898.2  | 259200 | recommended practical forecasting model |

## LightGBM vs best baseline

| Series group   | Horizon   | ML model                 |   ML WAPE (%) | Best baseline     |   Baseline WAPE (%) |   Relative WAPE improvement (%) |
|:---------------|:----------|:-------------------------|--------------:|:------------------|--------------------:|--------------------------------:|
| aggregate      | 1_hour    | lightgbm_global_by_group |          2.58 | seasonal_naive_1d |                4.77 |                           45.84 |
| aggregate      | 24_hours  | lightgbm_global_by_group |          3.97 | last_value        |                4.77 |                           16.78 |
| aggregate      | 7_days    | lightgbm_global_by_group |          5.43 | last_value        |                6.27 |                           13.42 |
| client         | 1_hour    | lightgbm_global_by_group |          8.63 | seasonal_naive_1d |               10.47 |                           17.59 |
| client         | 24_hours  | lightgbm_global_by_group |          9.62 | last_value        |               10.47 |                            8.11 |
| client         | 7_days    | lightgbm_global_by_group |         10.88 | last_value        |               12.07 |                            9.86 |

## Why LightGBM is the practical winner

LightGBM is the practical winner because it improves on strong seasonal
baselines across all native 15-minute aggregate/client horizon groups,
uses transparent lag/rolling/calendar features, and keeps runtime
manageable. This gives the project a defensible production-style
recommendation rather than relying on a more complex model that only
works in a narrower selected-series evaluation scope.

## Best model within each evaluation scope

The table below keeps the native 15-minute full evaluation, the
selected hourly statistical evaluation, and the selected hourly neural
evaluation in separate scopes. These scopes should not be treated as
interchangeable.

| comparison_scope                       | series_group   | horizon_label   | stage              | model_family          | model                    |     wape |       mae |     rmse |   n_obs |
|:---------------------------------------|:---------------|:----------------|:-------------------|:----------------------|:-------------------------|---------:|----------:|---------:|--------:|
| hourly_selected_neural_evaluation      | aggregate      | 1_hour          | neural_nhits       | neural_forecasting    | nhits                    |  2.28003 |  3284.38  |  4026.05 |       3 |
| hourly_selected_neural_evaluation      | aggregate      | 24_hours        | neural_nhits       | neural_forecasting    | nhits                    |  5.93252 | 11517.9   | 21666.8  |      72 |
| hourly_selected_neural_evaluation      | aggregate      | 7_days          | neural_nhits       | neural_forecasting    | nhits                    | 12.0432  | 22139.9   | 37759.5  |     504 |
| hourly_selected_neural_evaluation      | client         | 1_hour          | neural_nhits       | neural_forecasting    | nhits                    | 12.0817  |  1844.98  |  2780.54 |       9 |
| hourly_selected_neural_evaluation      | client         | 24_hours        | neural_nhits       | neural_forecasting    | nhits                    |  9.46368 |  1848.56  |  2693.67 |     216 |
| hourly_selected_neural_evaluation      | client         | 7_days          | neural_nhits       | neural_forecasting    | nhits                    | 16.3385  |  3081.11  |  4563.78 |    1512 |
| hourly_selected_statistical_evaluation | aggregate      | 1_hour          | statistical_models | classical_statistical | sarimax                  |  1.99299 |  2507.05  |  3257.15 |      30 |
| hourly_selected_statistical_evaluation | aggregate      | 24_hours        | statistical_models | classical_statistical | sarimax                  |  5.92793 |  8770.09  | 13729.6  |      30 |
| hourly_selected_statistical_evaluation | aggregate      | 7_days          | statistical_models | classical_statistical | sarimax                  |  8.8685  | 13185.5   | 15655.7  |      24 |
| hourly_selected_statistical_evaluation | client         | 1_hour          | statistical_models | classical_statistical | sarimax                  | 11.5802  |  1302.63  |  2220.49 |      90 |
| hourly_selected_statistical_evaluation | client         | 24_hours        | statistical_models | classical_statistical | sarimax                  | 11.3163  |  1691.64  |  2432.99 |      90 |
| hourly_selected_statistical_evaluation | client         | 7_days          | statistical_models | classical_statistical | ets                      | 22.1037  |  3351.47  |  4228.68 |      72 |
| native_15min_full_evaluation           | aggregate      | 1_hour          | lightgbm_ml        | machine_learning      | lightgbm_global_by_group |  2.58117 |  5454.41  |  8369.78 |    8640 |
| native_15min_full_evaluation           | aggregate      | 24_hours        | lightgbm_ml        | machine_learning      | lightgbm_global_by_group |  3.96596 |  8380.66  | 13255.2  |    8640 |
| native_15min_full_evaluation           | aggregate      | 7_days          | lightgbm_ml        | machine_learning      | lightgbm_global_by_group |  5.42842 | 11471.1   | 18823.9  |    8640 |
| native_15min_full_evaluation           | client         | 1_hour          | lightgbm_ml        | machine_learning      | lightgbm_global_by_group |  8.63153 |   419.369 |  1343.39 |  259200 |
| native_15min_full_evaluation           | client         | 24_hours        | lightgbm_ml        | machine_learning      | lightgbm_global_by_group |  9.62436 |   467.606 |  1512.38 |  259200 |
| native_15min_full_evaluation           | client         | 7_days          | lightgbm_ml        | machine_learning      | lightgbm_global_by_group | 10.8757  |   528.401 |  1898.2  |  259200 |

## Neural forecasting note

NHITS completed successfully and provides evidence of modern neural
forecasting exposure. It should be presented as a lightweight
experiment, not the main production recommendation.

| Series group   | Horizon   | Neural model   |   Neural WAPE (%) | Best internal baseline   |   Baseline WAPE (%) | Beat baseline by WAPE   |
|:---------------|:----------|:---------------|------------------:|:-------------------------|--------------------:|:------------------------|
| aggregate      | 1_hour    | nhits          |              2.28 | seasonal_naive_1w        |                6.87 | True                    |
| aggregate      | 24_hours  | nhits          |              5.93 | seasonal_naive_1w        |                2.58 | False                   |
| aggregate      | 7_days    | nhits          |             12.04 | seasonal_naive_1w        |               10.18 | False                   |
| client         | 1_hour    | nhits          |             12.08 | seasonal_naive_1d        |               11.45 | False                   |
| client         | 24_hours  | nhits          |              9.46 | seasonal_naive_1w        |                8.15 | False                   |
| client         | 7_days    | nhits          |             16.34 | seasonal_naive_1w        |               11.49 | False                   |

## Interpretation guidance

- WAPE is the primary ranking metric because many client-level readings are near zero.
- MAE/RMSE remain useful for absolute-error interpretation.
- Native 15-minute LightGBM results, hourly selected-series classical
  results, and hourly selected-series neural results are reported in
  separate comparison scopes.
- Advanced models are only useful when they beat strong seasonal
  baselines or provide a clear interpretability/runtime tradeoff.
