# anomaly-detection stage Anomaly Detection Report

## Purpose

This stage converts forecasting residuals and observed consumption patterns into candidate anomaly events. It is designed as a practical portfolio-grade anomaly layer rather than a fully automated incident-management system.

## Input source

- **Prediction source**: `data/interim/ml/ml_predictions.parquet`
- **Source name**: lightgbm_forecast
- **Prediction rows loaded**: 803520
- **Prediction rows scored**: 803520
- **Series scored**: 31

## Methods

1. **Forecast residual anomalies**: flags target timestamps where model residuals are unusually large within the same series/model/horizon group.
2. **Rolling observed z-score anomalies**: flags observed consumption values that are far outside their own trailing rolling history.
3. **Daily pattern breaks**: flags daily total-load behavior that deviates from a trailing robust daily expectation.

## Configuration

- **Horizons filter**: None
- **Models filter**: None
- **Series groups filter**: None
- **Residual z threshold**: 4.0
- **Percentage error threshold**: 60.0%
- **Rolling window steps**: 672
- **Rolling z threshold**: 5.0
- **Daily trailing days**: 21
- **Daily z threshold**: 4.0

## Anomaly count by method

| anomaly_method          |   anomaly_count |   series_count |   max_anomaly_score |   mean_anomaly_score |
|:------------------------|----------------:|---------------:|--------------------:|---------------------:|
| forecast_residual       |            9942 |             31 |            518.769  |              9.82802 |
| daily_pattern_break     |              41 |             25 |             30.2913 |             10.3125  |
| rolling_observed_zscore |              17 |              3 |             26.962  |             10.5159  |

## Highest-severity anomaly examples

| anomaly_method    | anomaly_reason                              | series_group   | unique_id   | model                    |   horizon_steps | horizon_label   | origin_ds           | target_ds           |    y_true |    y_pred |   residual |   abs_error |   absolute_percentage_error |   residual_robust_z |   residual_robust_z_abs |   rolling_z |   rolling_mean |   rolling_std |   daily_value |   daily_expected |   daily_robust_z |   anomaly_score |
|:------------------|:--------------------------------------------|:---------------|:------------|:-------------------------|----------------:|:----------------|:--------------------|:--------------------|----------:|----------:|-----------:|------------:|----------------------------:|--------------------:|------------------------:|------------:|---------------:|--------------:|--------------:|-----------------:|-----------------:|----------------:|
| forecast_residual | large residual z-score and percentage error | client         | MT_370      | lightgbm_global_by_group |               4 | 1_hour          | 2014-10-26 17:15:00 | 2014-10-26 18:15:00 |  54.0541  | 16879     | -16824.9   |   16824.9   |                    31126.1  |            -9.11325 |                 9.11325 |         nan |            nan |           nan |           nan |              nan |              nan |         518.769 |
| forecast_residual | large residual z-score and percentage error | client         | MT_370      | lightgbm_global_by_group |             672 | 7_days          | 2014-10-19 18:15:00 | 2014-10-26 18:15:00 |  54.0541  | 15449.7   | -15395.6   |   15395.6   |                    28481.9  |            -5.05533 |                 5.05533 |         nan |            nan |           nan |           nan |              nan |              nan |         474.699 |
| forecast_residual | large residual z-score and percentage error | client         | MT_370      | lightgbm_global_by_group |              96 | 24_hours        | 2014-10-25 18:15:00 | 2014-10-26 18:15:00 |  54.0541  | 14352.2   | -14298.2   |   14298.2   |                    26451.6  |            -5.42096 |                 5.42096 |         nan |            nan |           nan |           nan |              nan |              nan |         440.861 |
| forecast_residual | large residual z-score and percentage error | client         | MT_345      | lightgbm_global_by_group |             672 | 7_days          | 2014-11-07 05:30:00 | 2014-11-14 05:30:00 |   4.83092 |  1020.34  |  -1015.51  |    1015.51  |                    21021    |            -6.77859 |                 6.77859 |         nan |            nan |           nan |           nan |              nan |              nan |         350.35  |
| forecast_residual | large residual z-score and percentage error | client         | MT_345      | lightgbm_global_by_group |              96 | 24_hours        | 2014-11-13 05:30:00 | 2014-11-14 05:30:00 |   4.83092 |   946.043 |   -941.212 |     941.212 |                    19483.1  |            -6.59364 |                 6.59364 |         nan |            nan |           nan |           nan |              nan |              nan |         324.718 |
| forecast_residual | large residual z-score and percentage error | client         | MT_345      | lightgbm_global_by_group |               4 | 1_hour          | 2014-11-14 04:30:00 | 2014-11-14 05:30:00 |   4.83092 |   741.392 |   -736.561 |     736.561 |                    15246.8  |            -4.41973 |                 4.41973 |         nan |            nan |           nan |           nan |              nan |              nan |         254.113 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |             672 | 7_days          | 2014-11-04 16:30:00 | 2014-11-11 16:30:00 | 104.167   | 12501.4   | -12397.2   |   12397.2   |                    11901.3  |           -17.8218  |                17.8218  |         nan |            nan |           nan |           nan |              nan |              nan |         198.355 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |               4 | 1_hour          | 2014-11-11 15:30:00 | 2014-11-11 16:30:00 | 104.167   | 12353.7   | -12249.5   |   12249.5   |                    11759.5  |           -10.359   |                10.359   |         nan |            nan |           nan |           nan |              nan |              nan |         195.992 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |               4 | 1_hour          | 2014-11-18 15:30:00 | 2014-11-18 16:30:00 | 104.167   | 12353.7   | -12249.5   |   12249.5   |                    11759.5  |           -10.359   |                10.359   |         nan |            nan |           nan |           nan |              nan |              nan |         195.992 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |               4 | 1_hour          | 2014-11-25 15:30:00 | 2014-11-25 16:30:00 | 104.167   | 12353.7   | -12249.5   |   12249.5   |                    11759.5  |           -10.359   |                10.359   |         nan |            nan |           nan |           nan |              nan |              nan |         195.992 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |               4 | 1_hour          | 2014-12-02 15:30:00 | 2014-12-02 16:30:00 | 104.167   | 12353.7   | -12249.5   |   12249.5   |                    11759.5  |           -10.359   |                10.359   |         nan |            nan |           nan |           nan |              nan |              nan |         195.992 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |               4 | 1_hour          | 2014-12-09 15:30:00 | 2014-12-09 16:30:00 | 104.167   | 12353.7   | -12249.5   |   12249.5   |                    11759.5  |           -10.359   |                10.359   |         nan |            nan |           nan |           nan |              nan |              nan |         195.992 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |               4 | 1_hour          | 2014-12-16 15:30:00 | 2014-12-16 16:30:00 | 104.167   | 12353.7   | -12249.5   |   12249.5   |                    11759.5  |           -10.359   |                10.359   |         nan |            nan |           nan |           nan |              nan |              nan |         195.992 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |               4 | 1_hour          | 2014-12-23 15:30:00 | 2014-12-23 16:30:00 | 104.167   | 12353.7   | -12249.5   |   12249.5   |                    11759.5  |           -10.359   |                10.359   |         nan |            nan |           nan |           nan |              nan |              nan |         195.992 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |               4 | 1_hour          | 2014-12-30 15:30:00 | 2014-12-30 16:30:00 | 104.167   | 12353.7   | -12249.5   |   12249.5   |                    11759.5  |           -10.359   |                10.359   |         nan |            nan |           nan |           nan |              nan |              nan |         195.992 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |              96 | 24_hours        | 2014-12-29 16:30:00 | 2014-12-30 16:30:00 | 104.167   | 12053.9   | -11949.8   |   11949.8   |                    11471.8  |           -10.1993  |                10.1993  |         nan |            nan |           nan |           nan |              nan |              nan |         191.196 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |              96 | 24_hours        | 2014-11-10 16:30:00 | 2014-11-11 16:30:00 | 104.167   | 12002.4   | -11898.3   |   11898.3   |                    11422.4  |           -10.1556  |                10.1556  |         nan |            nan |           nan |           nan |              nan |              nan |         190.373 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |              96 | 24_hours        | 2014-11-17 16:30:00 | 2014-11-18 16:30:00 | 104.167   | 12002.4   | -11898.3   |   11898.3   |                    11422.4  |           -10.1556  |                10.1556  |         nan |            nan |           nan |           nan |              nan |              nan |         190.373 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |              96 | 24_hours        | 2014-11-24 16:30:00 | 2014-11-25 16:30:00 | 104.167   | 12002.4   | -11898.3   |   11898.3   |                    11422.4  |           -10.1556  |                10.1556  |         nan |            nan |           nan |           nan |              nan |              nan |         190.373 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |              96 | 24_hours        | 2014-12-01 16:30:00 | 2014-12-02 16:30:00 | 104.167   | 12002.4   | -11898.3   |   11898.3   |                    11422.4  |           -10.1556  |                10.1556  |         nan |            nan |           nan |           nan |              nan |              nan |         190.373 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |              96 | 24_hours        | 2014-12-08 16:30:00 | 2014-12-09 16:30:00 | 104.167   | 12002.4   | -11898.3   |   11898.3   |                    11422.4  |           -10.1556  |                10.1556  |         nan |            nan |           nan |           nan |              nan |              nan |         190.373 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |              96 | 24_hours        | 2014-12-15 16:30:00 | 2014-12-16 16:30:00 | 104.167   | 12002.4   | -11898.3   |   11898.3   |                    11422.4  |           -10.1556  |                10.1556  |         nan |            nan |           nan |           nan |              nan |              nan |         190.373 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |              96 | 24_hours        | 2014-12-22 16:30:00 | 2014-12-23 16:30:00 | 104.167   | 12002.4   | -11898.3   |   11898.3   |                    11422.4  |           -10.1556  |                10.1556  |         nan |            nan |           nan |           nan |              nan |              nan |         190.373 |
| forecast_residual | large residual z-score and percentage error | client         | MT_279      | lightgbm_global_by_group |             672 | 7_days          | 2014-11-11 16:30:00 | 2014-11-18 16:30:00 | 104.167   | 11062.6   | -10958.5   |   10958.5   |                    10520.1  |           -15.766   |                15.766   |         nan |            nan |           nan |           nan |              nan |              nan |         175.335 |
| forecast_residual | large residual z-score and percentage error | client         | MT_328      | lightgbm_global_by_group |               4 | 1_hour          | 2014-12-03 07:30:00 | 2014-12-03 08:30:00 |  14.8148  |  1331.31  |  -1316.5   |    1316.5   |                     8886.35 |           -11.9972  |                11.9972  |         nan |            nan |           nan |           nan |              nan |              nan |         148.106 |
| forecast_residual | large residual z-score and percentage error | client         | MT_328      | lightgbm_global_by_group |             672 | 7_days          | 2014-11-26 08:30:00 | 2014-12-03 08:30:00 |  14.8148  |  1236.55  |  -1221.74  |    1221.74  |                     8246.74 |           -10.6988  |                10.6988  |         nan |            nan |           nan |           nan |              nan |              nan |         137.446 |
| forecast_residual | large residual z-score and percentage error | client         | MT_370      | lightgbm_global_by_group |               4 | 1_hour          | 2014-10-26 17:30:00 | 2014-10-26 18:30:00 | 216.216   | 16879     | -16662.8   |   16662.8   |                     7706.54 |            -9.02494 |                 9.02494 |         nan |            nan |           nan |           nan |              nan |              nan |         128.442 |
| forecast_residual | large residual z-score and percentage error | client         | MT_328      | lightgbm_global_by_group |             672 | 7_days          | 2014-12-22 08:15:00 | 2014-12-29 08:15:00 |  14.8148  |  1145.45  |  -1130.63  |    1130.63  |                     7631.76 |            -9.81023 |                 9.81023 |         nan |            nan |           nan |           nan |              nan |              nan |         127.196 |
| forecast_residual | large residual z-score and percentage error | client         | MT_328      | lightgbm_global_by_group |              96 | 24_hours        | 2014-12-28 08:15:00 | 2014-12-29 08:15:00 |  14.8148  |  1135.39  |  -1120.57  |    1120.57  |                     7563.88 |           -12.5662  |                12.5662  |         nan |            nan |           nan |           nan |              nan |              nan |         126.065 |
| forecast_residual | large residual z-score and percentage error | client         | MT_328      | lightgbm_global_by_group |              96 | 24_hours        | 2014-12-02 08:30:00 | 2014-12-03 08:30:00 |  14.8148  |  1103.18  |  -1088.36  |    1088.36  |                     7346.44 |           -12.1808  |                12.1808  |         nan |            nan |           nan |           nan |              nan |              nan |         122.441 |

## Series-level summary

| series_group   | unique_id       | anomaly_method          |   anomaly_count | first_anomaly       | last_anomaly        |   max_anomaly_score |   mean_anomaly_score |   mean_abs_error |   mean_absolute_percentage_error |
|:---------------|:----------------|:------------------------|----------------:|:--------------------|:--------------------|--------------------:|---------------------:|-----------------:|---------------------------------:|
| client         | MT_364          | forecast_residual       |            1669 | 2014-10-03 09:45:00 | 2014-12-31 23:00:00 |            61.8512  |              9.71232 |         2139.05  |                         103.041  |
| client         | MT_362          | forecast_residual       |            1144 | 2014-10-03 09:15:00 | 2014-12-27 15:00:00 |            64.6768  |              9.07817 |        25954.6   |                          53.6446 |
| client         | MT_351          | forecast_residual       |             935 | 2014-10-03 09:45:00 | 2014-12-31 23:15:00 |            23.1272  |              9.37066 |         1134.46  |                          72.4961 |
| client         | MT_339          | forecast_residual       |             685 | 2014-10-03 11:45:00 | 2014-12-31 22:15:00 |            15.2911  |              7.87161 |         1755.46  |                          56.2748 |
| client         | MT_357          | forecast_residual       |             598 | 2014-10-03 22:00:00 | 2014-12-31 23:00:00 |            51.2475  |              9.53316 |         1271.52  |                         133.558  |
| client         | MT_323          | forecast_residual       |             474 | 2014-10-03 06:30:00 | 2014-12-31 22:00:00 |            12.7113  |              8.01274 |         1048.34  |                          80.0949 |
| client         | MT_363          | forecast_residual       |             418 | 2014-10-03 11:30:00 | 2014-12-31 23:30:00 |            19.9888  |              8.73734 |         1358.65  |                          70.4455 |
| aggregate      | aggregate_total | forecast_residual       |             361 | 2014-10-03 13:30:00 | 2014-12-31 21:15:00 |            24.0518  |              8.19489 |        69244.1   |                          37.2055 |
| client         | MT_345          | forecast_residual       |             312 | 2014-10-11 17:00:00 | 2014-12-31 23:30:00 |           350.35    |             11.5772  |         1156.63  |                         228.82   |
| client         | MT_218          | forecast_residual       |             306 | 2014-10-03 23:30:00 | 2014-12-31 23:15:00 |            22.3147  |              8.04623 |          676.422 |                         102.327  |
| client         | MT_213          | forecast_residual       |             273 | 2014-10-15 13:45:00 | 2014-12-31 23:15:00 |            24.2512  |              8.72702 |          594.434 |                         125.012  |
| client         | MT_279          | forecast_residual       |             246 | 2014-10-09 03:00:00 | 2014-12-30 16:30:00 |           198.355   |             27.03    |         9891.89  |                        4147.91   |
| client         | MT_328          | forecast_residual       |             226 | 2014-10-12 22:30:00 | 2014-12-31 23:30:00 |           148.106   |             12.9269  |          814.494 |                         441.568  |
| client         | MT_064          | forecast_residual       |             222 | 2014-10-26 01:00:00 | 2014-12-30 15:30:00 |            23.9634  |             11.6776  |         1710.46  |                          51.1808 |
| client         | MT_208          | forecast_residual       |             215 | 2014-10-03 10:45:00 | 2014-12-31 23:45:00 |            26.0332  |              8.84371 |         3172.88  |                         105.968  |
| client         | MT_220          | forecast_residual       |             215 | 2014-10-06 06:15:00 | 2014-12-31 22:45:00 |            14.4341  |              9.05641 |         1944.13  |                         135.799  |
| client         | MT_191          | forecast_residual       |             200 | 2014-10-22 01:15:00 | 2014-12-31 23:00:00 |            11.9249  |              8.56144 |         1100.01  |                         122.007  |
| client         | MT_216          | forecast_residual       |             199 | 2014-10-03 00:00:00 | 2014-12-31 23:45:00 |            12.4784  |              9.06452 |         1133.64  |                         112.407  |
| client         | MT_166          | forecast_residual       |             168 | 2014-10-20 07:15:00 | 2014-12-31 22:00:00 |            11.4453  |              7.57825 |          767.838 |                         107.595  |
| client         | MT_314          | forecast_residual       |             163 | 2014-10-07 11:15:00 | 2014-12-31 21:30:00 |            17.5641  |              7.40248 |          583.441 |                          72.2762 |
| client         | MT_228          | forecast_residual       |             161 | 2014-10-03 01:00:00 | 2014-12-31 23:45:00 |             9.61023 |              7.54634 |         2339.7   |                          67.4511 |
| client         | MT_276          | forecast_residual       |             126 | 2014-10-12 07:15:00 | 2014-12-31 20:15:00 |             8.77511 |              6.69279 |          952.197 |                          56.3375 |
| client         | MT_224          | forecast_residual       |             120 | 2014-10-11 07:45:00 | 2014-12-31 22:00:00 |            11.1559  |              7.46528 |         1472.48  |                          63.9072 |
| client         | MT_196          | forecast_residual       |              95 | 2014-10-03 15:45:00 | 2014-12-31 23:15:00 |             8.8183  |              6.74105 |         8698.94  |                          59.3217 |
| client         | MT_370          | forecast_residual       |              93 | 2014-10-05 07:00:00 | 2014-11-16 19:00:00 |           518.769   |             34.3376  |        13534.6   |                        2116.86   |
| client         | MT_241          | forecast_residual       |              86 | 2014-10-26 01:00:00 | 2014-12-31 21:45:00 |             9.79346 |              6.9753  |         1474.1   |                          89.644  |
| client         | MT_161          | forecast_residual       |              75 | 2014-10-07 09:15:00 | 2014-12-31 23:15:00 |            67.8189  |             16.5214  |         1111.65  |                         685.34   |
| client         | MT_163          | forecast_residual       |              63 | 2014-10-26 01:00:00 | 2014-12-31 23:45:00 |            14.9205  |              8.05238 |         1479.73  |                          82.2532 |
| client         | MT_147          | forecast_residual       |              40 | 2014-10-26 01:00:00 | 2014-11-17 10:30:00 |            42.8118  |             18.9168  |         1488.45  |                          41.9945 |
| client         | MT_194          | forecast_residual       |              38 | 2014-10-23 09:00:00 | 2014-12-31 23:30:00 |            17.1053  |              9.36734 |         1678.97  |                         122.462  |
| client         | MT_157          | forecast_residual       |              16 | 2014-10-26 01:00:00 | 2014-10-26 02:45:00 |            11.1651  |              8.78726 |         2519.75  |                          58.9031 |
| client         | MT_161          | rolling_observed_zscore |               9 | 2014-10-07 09:30:00 | 2014-10-26 01:45:00 |             8.14921 |              7.15009 |         1523.17  |                        1191.46   |
| client         | MT_163          | daily_pattern_break     |               6 | 2014-11-02 00:00:00 | 2014-12-25 00:00:00 |            11.3261  |              9.36007 |        52631.7   |                          29.9886 |
| client         | MT_147          | rolling_observed_zscore |               4 | 2014-10-26 01:00:00 | 2014-10-26 01:45:00 |            26.962   |             17.9353  |         2859.95  |                          53.5935 |
| client         | MT_163          | rolling_observed_zscore |               4 | 2014-10-26 01:00:00 | 2014-10-26 01:45:00 |            13.1637  |             10.6696  |         2311.69  |                          50.3257 |
| client         | MT_370          | daily_pattern_break     |               4 | 2014-12-13 00:00:00 | 2014-12-25 00:00:00 |             9.73931 |              7.95436 |       928716     |                         125.539  |
| client         | MT_166          | daily_pattern_break     |               3 | 2014-11-04 00:00:00 | 2014-12-25 00:00:00 |            10.6906  |              8.24346 |        25954.8   |                          35.7739 |
| client         | MT_218          | daily_pattern_break     |               2 | 2014-12-24 00:00:00 | 2014-12-25 00:00:00 |            18.7093  |             12.6271  |        32844     |                          46.8231 |
| client         | MT_357          | daily_pattern_break     |               2 | 2014-12-25 00:00:00 | 2014-12-31 00:00:00 |            15.1188  |             10.6737  |        74882.6   |                          97.0972 |
| client         | MT_328          | daily_pattern_break     |               2 | 2014-12-24 00:00:00 | 2014-12-25 00:00:00 |            14.6093  |             10.405   |        34807.4   |                          57.4594 |

## Daily pattern-break examples

| series_group   | unique_id       | target_ds           |      daily_value |   daily_expected |   daily_robust_z |   anomaly_score |
|:---------------|:----------------|:--------------------|-----------------:|-----------------:|-----------------:|----------------:|
| client         | MT_279          | 2014-12-25 00:00:00 |   7109.17        |      1.04936e+06 |        -30.2913  |        30.2913  |
| client         | MT_218          | 2014-12-25 00:00:00 |  64168.2         | 113091           |        -18.7093  |        18.7093  |
| client         | MT_339          | 2014-12-25 00:00:00 | 124569           | 260379           |        -15.193   |        15.193   |
| client         | MT_357          | 2014-12-25 00:00:00 |  66166.7         | 174167           |        -15.1188  |        15.1188  |
| client         | MT_191          | 2014-12-25 00:00:00 |  73784.2         | 161914           |        -14.7809  |        14.7809  |
| client         | MT_328          | 2014-12-25 00:00:00 |  54940.7         | 108689           |        -14.6093  |        14.6093  |
| aggregate      | aggregate_total | 2014-12-25 00:00:00 |      1.07091e+07 |      1.91084e+07 |        -14.2722  |        14.2722  |
| client         | MT_363          | 2014-12-25 00:00:00 |  96645.6         | 216700           |        -13.8365  |        13.8365  |
| client         | MT_216          | 2014-12-25 00:00:00 |  82923.6         | 166412           |        -13.4523  |        13.4523  |
| client         | MT_241          | 2014-12-25 00:00:00 | 139198           | 225296           |        -12.611   |        12.611   |
| client         | MT_196          | 2014-12-25 00:00:00 | 967625           |      1.69275e+06 |        -11.7735  |        11.7735  |
| client         | MT_213          | 2014-12-25 00:00:00 |  45572.7         |  90049.9         |        -11.6805  |        11.6805  |
| client         | MT_163          | 2014-12-14 00:00:00 | 180247           | 231435           |        -11.3261  |        11.3261  |
| client         | MT_163          | 2014-12-25 00:00:00 | 151171           | 229876           |        -11.2387  |        11.2387  |
| client         | MT_220          | 2014-12-25 00:00:00 | 116114           | 250722           |        -10.7373  |        10.7373  |
| client         | MT_166          | 2014-12-25 00:00:00 |  59876.7         | 109208           |        -10.6906  |        10.6906  |
| client         | MT_163          | 2014-11-09 00:00:00 | 193207           | 236431           |        -10.6058  |        10.6058  |
| client         | MT_157          | 2014-12-31 00:00:00 | 192893           | 264928           |        -10.42    |        10.42    |
| client         | MT_157          | 2014-12-25 00:00:00 | 184965           | 268014           |         -9.97305 |         9.97305 |
| client         | MT_370          | 2014-12-14 00:00:00 | 777568           |      1.70638e+06 |         -9.73931 |         9.73931 |
| client         | MT_163          | 2014-11-02 00:00:00 | 197380           | 236982           |         -9.31871 |         9.31871 |
| client         | MT_228          | 2014-12-25 00:00:00 | 254526           | 451158           |         -9.23039 |         9.23039 |
| client         | MT_064          | 2014-12-25 00:00:00 |   1615.38        | 161000           |         -8.90156 |         8.90156 |
| client         | MT_370          | 2014-12-13 00:00:00 | 975243           |      1.70865e+06 |         -7.69033 |         7.69033 |
| client         | MT_362          | 2014-12-25 00:00:00 |      2.2101e+06  |      3.1138e+06  |         -7.6097  |         7.6097  |
| client         | MT_224          | 2014-12-25 00:00:00 | 180962           | 269892           |         -7.57449 |         7.57449 |
| client         | MT_208          | 2014-12-25 00:00:00 | 320496           | 523563           |         -7.32872 |         7.32872 |
| client         | MT_163          | 2014-12-07 00:00:00 | 176380           | 231435           |         -7.30235 |         7.30235 |
| client         | MT_166          | 2014-11-05 00:00:00 | 113992           | 128721           |         -7.24713 |         7.24713 |
| client         | MT_370          | 2014-12-24 00:00:00 | 725676           |      1.71514e+06 |         -7.22443 |         7.22443 |

## Interpretation notes

- These are candidate anomalies, not automatically confirmed real-world faults. They need domain review, calendar-event context, and potentially weather/holiday data.
- Residual anomalies are only as reliable as the forecasting model used as the residual source. LightGBM is the default because it is the strongest practical model produced so far.
- Percentage error can exaggerate events for near-zero clients, so WAPE-style thinking and absolute error columns should be considered together.
- Daily pattern-break detection is retrospective and useful for reporting, but a live monitoring workflow would need stricter online thresholds and alert routing.

## Generated artifacts

- **anomaly_report**: `reports/anomaly_detection_report.md`
- **anomaly_manifest**: `reports/anomaly_detection_manifest.json`
- **anomalies_csv**: `reports/tables/anomalies.csv`
- **anomalies_parquet**: `data/interim/anomalies/anomalies.parquet`
- **series_summary**: `reports/tables/anomaly_summary_by_series.csv`
- **method_summary**: `reports/tables/anomaly_method_summary.csv`
- **residual_summary**: `reports/tables/residual_anomaly_summary.csv`
- **rolling_summary**: `reports/tables/rolling_anomaly_summary.csv`
- **pattern_break_days**: `reports/tables/pattern_break_days.csv`
- **forecast_examples**: `reports/figures/anomaly_forecast_examples.png`
- **daily_pattern_break_examples**: `reports/figures/anomaly_daily_pattern_breaks.png`
