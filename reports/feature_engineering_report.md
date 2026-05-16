# feature-engineering stage Feature Engineering Report

## Purpose

This report describes the leakage-safe supervised feature matrix generated for machine-learning forecasting. Features are attached to forecast-origin timestamps; targets are shifted into the future by each configured horizon.

## Leakage-safety contract

- Feature rows are indexed by `origin_ds` and `target_ds`.
- `y_origin` is the last observed value available at forecast origin.
- `lag_*` features are shifted per series and never use target values.
- `rolling_*` features are computed from `y_origin.shift(1)` per series.
- Target calendar features are allowed because the future timestamp is known.
- Split assignment is based on `target_ds`, not `origin_ds`.

## Evaluation window inherited from baseline stage

- **Evaluation start**: 2014-10-03T00:00:00
- **Evaluation end**: 2014-12-31T23:45:00

## Feature matrix shape

- Rows: 12,957,287
- Series: 31
- Horizons: 3
- Model feature columns: 47

## Rows by split

| split      |     rows |
|:-----------|---------:|
| train      | 12153767 |
| evaluation |   803520 |

## Rows by horizon

| horizon_label   |   horizon_steps |    rows |
|:----------------|----------------:|--------:|
| 1_hour          |               4 | 4326949 |
| 24_hours        |              96 | 4324097 |
| 7_days          |             672 | 4306241 |

## Feature columns

| feature                 |
|:------------------------|
| y_origin                |
| origin_hour             |
| origin_minute           |
| origin_quarter_hour     |
| origin_day_of_week      |
| origin_day_of_month     |
| origin_day_of_year      |
| origin_week_of_year     |
| origin_month            |
| origin_is_weekend       |
| origin_quarter_hour_sin |
| origin_quarter_hour_cos |
| origin_day_of_week_sin  |
| origin_day_of_week_cos  |
| origin_month_sin        |
| origin_month_cos        |
| lag_1                   |
| lag_4                   |
| lag_96                  |
| lag_672                 |
| rolling_mean_4          |
| rolling_std_4           |
| rolling_min_4           |
| rolling_max_4           |
| rolling_mean_96         |
| rolling_std_96          |
| rolling_min_96          |
| rolling_max_96          |
| rolling_mean_672        |
| rolling_std_672         |
| rolling_min_672         |
| rolling_max_672         |
| target_hour             |
| target_minute           |
| target_quarter_hour     |
| target_day_of_week      |
| target_day_of_month     |
| target_day_of_year      |
| target_week_of_year     |
| target_month            |
| target_is_weekend       |
| target_quarter_hour_sin |
| target_quarter_hour_cos |
| target_day_of_week_sin  |
| target_day_of_week_cos  |
| target_month_sin        |
| target_month_cos        |

## Row-retention summary

| series_group   |   unique_id |   horizon_steps | horizon_label   |    rows |   train_rows |   evaluation_rows |   series_count |   original_origin_rows |   feature_columns |   feature_null_count_after_filtering |   target_min |   target_max |   target_mean |
|:---------------|------------:|----------------:|:----------------|--------:|-------------:|------------------:|---------------:|-----------------------:|------------------:|-------------------------------------:|-------------:|-------------:|--------------:|
| aggregate      |         nan |               4 | 1_hour          |  139579 |       130939 |              8640 |              1 |                4347936 |                32 |                                    0 |      342.596 |       452653 |     195962    |
| all            |         nan |               4 | 1_hour          | 4326949 |      4059109 |            267840 |             31 |                4347936 |                32 |                                    0 |        0     |       452653 |      10703.9  |
| client         |         nan |               4 | 1_hour          | 4187370 |      3928170 |            259200 |             30 |                4347936 |                32 |                                    0 |        0     |       192800 |       4528.68 |
| aggregate      |         nan |              96 | 24_hours        |  139487 |       130847 |              8640 |              1 |                4347936 |                32 |                                    0 |      342.596 |       452653 |     196011    |
| all            |         nan |              96 | 24_hours        | 4324097 |      4056257 |            267840 |             31 |                4347936 |                32 |                                    0 |        0     |       452653 |      10706.7  |
| client         |         nan |              96 | 24_hours        | 4184610 |      3925410 |            259200 |             30 |                4347936 |                32 |                                    0 |        0     |       192800 |       4529.93 |
| aggregate      |         nan |             672 | 7_days          |  138911 |       130271 |              8640 |              1 |                4347936 |                32 |                                    0 |      342.596 |       452653 |     196339    |
| all            |         nan |             672 | 7_days          | 4306241 |      4038401 |            267840 |             31 |                4347936 |                32 |                                    0 |        0     |       452653 |      10725.2  |
| client         |         nan |             672 | 7_days          | 4167330 |      3908130 |            259200 |             30 |                4347936 |                32 |                                    0 |        0     |       192800 |       4538.1  |

## baseline context

The LightGBM models should compare against these best WAPE baselines before claiming an improvement.

| series_group   |   horizon_steps | horizon_label   | model             |   n_obs |   zero_actual_count |   mape_valid_count |       mae |     rmse |      bias |     mape |   smape |     wape |
|:---------------|----------------:|:----------------|:------------------|--------:|--------------------:|-------------------:|----------:|---------:|----------:|---------:|--------:|---------:|
| aggregate      |               4 | 1_hour          | seasonal_naive_1d |    8640 |                   0 |               8640 | 10070.6   | 18251.9  |  851.987  |  5.11783 | 4.99152 |  4.76567 |
| aggregate      |              96 | 24_hours        | last_value        |    8640 |                   0 |               8640 | 10070.6   | 18251.9  |  851.987  |  5.11783 | 4.99152 |  4.76567 |
| aggregate      |             672 | 7_days          | last_value        |    8640 |                   0 |               8640 | 13248.5   | 21793.9  | 4882.39   |  6.23927 | 5.85213 |  6.26955 |
| client         |               4 | 1_hour          | seasonal_naive_1d |  259200 |                 242 |             258958 |   508.862 |  1706.52 |   24.2797 | 10.7211  | 9.6853  | 10.4735  |
| client         |              96 | 24_hours        | last_value        |  259200 |                 242 |             258958 |   508.862 |  1706.52 |   24.2797 | 10.7211  | 9.6853  | 10.4735  |
| client         |             672 | 7_days          | last_value        |  259200 |                 242 |             258958 |   586.186 |  2374.23 |  141.017  | 10.8088  | 9.69977 | 12.065   |

## Notes for LightGBM stage

- Train models only on rows with `split == 'train'`.
- Evaluate on rows with `split == 'evaluation'`.
- Do not fit scalers or imputers on evaluation rows.
- Keep WAPE and sMAPE as primary comparison metrics because clients may have zeros.
- Use the same horizon labels as baseline stage for honest comparison.
