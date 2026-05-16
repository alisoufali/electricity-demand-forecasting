# EDA Report

## Purpose

This report summarizes exploratory analysis for the processed UCI electricity smart-meter dataset. The focus is seasonality, trend, client heterogeneity, data quality signals, and early anomaly candidates.

## Aggregate time-series summary

- **row_count**: 140256
- **start_timestamp**: 2011-01-01T00:15:00
- **end_timestamp**: 2015-01-01T00:00:00
- **duplicate_timestamps**: 0
- **observed_step_count**: 1
- **non_15min_step_count**: 0
- **expected_rows_from_range**: 140256
- **missing_timestamp_count**: 0
- **mean_load**: 195556.9425263531
- **median_load**: 167856.51352594822
- **min_load**: 342.5955085040956
- **max_load**: 452652.5955674096
- **std_load**: 84259.0597675017
- **zero_count**: 0

## Key findings and modeling implications

| topic | finding | modeling_implication |
| --- | --- | --- |
| Data continuity | Aggregate series has 140256 rows and 0 missing 15-minute timestamps. | Chronological validation can use the native 15-minute grid. |
| Client activity | 370 clients have nonzero activity; 43 clients are zero for more than half of the observed rows. | Individual-client models should account for activation and sparsity effects. |
| Client concentration | The largest selected contributor by total load is MT_362. | Aggregate demand can be smoother than individual loads, but high-load clients may dominate errors. |
| Anomaly candidates | The strongest candidate anomalous day is 2015-01-01. | Forecast residuals should be inspected in a later anomaly-detection stage. |

## Top clients by total load

| client_id | mean_load | max_load | zero_ratio | nonzero_ratio | total_load |
| --- | --- | --- | --- | --- | --- |
| MT_362 | 37608 | 192800 | 0.250385 | 0.749615 | 5.27475e+09 |
| MT_196 | 20744.2 | 78541.7 | 0.000156856 | 0.999843 | 2.90949e+09 |
| MT_279 | 12039 | 21414.2 | 0.000684463 | 0.999316 | 1.68854e+09 |
| MT_370 | 8722.36 | 30918.9 | 0.501433 | 0.498567 | 1.22336e+09 |
| MT_208 | 6662.03 | 14218.5 | 0.000156856 | 0.999843 | 9.3439e+08 |
| MT_228 | 5782.66 | 10473.7 | 8.55578e-05 | 0.999914 | 8.11052e+08 |
| MT_220 | 2951.45 | 7075.95 | 0.000106947 | 0.999893 | 4.13959e+08 |
| MT_364 | 2940.03 | 12386.4 | 0.25025 | 0.74975 | 4.12357e+08 |
| MT_194 | 2675 | 6038.14 | 0.000171116 | 0.999829 | 3.75185e+08 |
| MT_241 | 2616.87 | 5061.73 | 9.26877e-05 | 0.999907 | 3.67031e+08 |

## Generated artifacts

- **aggregate_autocorrelation**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/aggregate_autocorrelation.csv`
- **aggregate_daily_profile**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/aggregate_daily_profile.png`
- **aggregate_full_timeseries**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/aggregate_full_timeseries.png`
- **aggregate_monthly_trend**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/aggregate_monthly_trend.png`
- **aggregate_rolling_mean_std**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/aggregate_rolling_mean_std.png`
- **aggregate_time_summary**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/aggregate_time_summary.csv`
- **aggregate_weekly_profile**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/aggregate_weekly_profile.png`
- **anomaly_candidate_days**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/anomaly_candidate_days.csv`
- **anomaly_candidate_days_figure**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/anomaly_candidate_days.png`
- **autocorrelation_aggregate**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/autocorrelation_aggregate.png`
- **client_profile_summary**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/client_profile_summary.csv`
- **daily_profile_summary**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/daily_profile_summary.csv`
- **eda_key_findings**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/eda_key_findings.csv`
- **eda_manifest**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/eda_manifest.json`
- **eda_report**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/eda_report.md`
- **selected_clients_daily_profiles**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/selected_clients_daily_profiles.png`
- **selected_clients_timeseries**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/selected_clients_timeseries.png`
- **selected_clients_weekly_heatmap**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/figures/selected_clients_weekly_heatmap.png`
- **weekly_profile_summary**: `/home/alisoufali/Desktop/Projects/electricity-demand-forecasting/reports/tables/weekly_profile_summary.csv`

## Recommended next modeling decisions

1. Start baseline forecasting on the aggregate series and selected active clients.
2. Use same-time-yesterday and same-time-last-week seasonal naive baselines.
3. Treat zero-heavy or late-activation client behavior carefully before MAPE reporting.
4. Use the candidate anomaly days as qualitative examples in the later anomaly stage.
