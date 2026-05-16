# Raw Data Inspection Report

Raw file: `data/raw/uci_electricity/LD2011_2014.txt`

## Timestamp validation

- **rows**: 140256
- **start_timestamp**: 2011-01-01T00:15:00
- **end_timestamp**: 2015-01-01T00:00:00
- **duplicate_timestamps**: 0
- **expected_frequency**: 15min
- **observed_unique_step_count**: 1
- **non_15min_step_count**: 0
- **expected_rows_from_range**: 140256
- **missing_timestamp_count**: 0

## Dataset summary

- **row_count**: 140256
- **client_count**: 370
- **all_zero_client_count**: 0
- **active_client_count**: 370
- **total_missing_values**: 0
- **total_negative_values**: 0
- **global_min_load**: 0.0
- **global_max_load**: 192800.0
- **mean_total_load**: 195556.9425263531
- **max_total_load**: 452652.5955674096
- **rows_with_zero_total_load**: 0

## Top 10 clients by mean load

| client_id | mean_load | max_load | nonzero_ratio | first_nonzero_ds |
| --- | --- | --- | --- | --- |
| MT_362 | 37608 | 192800 | 0.749615 | 2012-01-01T00:15:00 |
| MT_196 | 20744.2 | 78541.7 | 0.999843 | 2011-01-01T00:15:00 |
| MT_279 | 12039 | 21414.2 | 0.999316 | 2011-01-01T00:15:00 |
| MT_370 | 8722.36 | 30918.9 | 0.498567 | 2013-01-01T00:15:00 |
| MT_208 | 6662.03 | 14218.5 | 0.999843 | 2011-01-01T00:15:00 |
| MT_228 | 5782.66 | 10473.7 | 0.999914 | 2011-01-01T00:15:00 |
| MT_220 | 2951.45 | 7075.95 | 0.999893 | 2011-01-01T00:15:00 |
| MT_364 | 2940.03 | 12386.4 | 0.74975 | 2012-01-01T00:15:00 |
| MT_194 | 2675 | 6038.14 | 0.999829 | 2011-01-01T00:15:00 |
| MT_241 | 2616.87 | 5061.73 | 0.999907 | 2011-01-01T00:15:00 |

## All-zero clients in inspected range

None

## Raw format notes

- Separator is semicolon (`;`).
- Decimal separator is comma (`,`).
- The first column is the timestamp column and is normalized to `ds`.
- Meter columns are named like `MT_001`, `MT_002`, ... `MT_370`.
- Values are kW readings at 15-minute intervals; interval kWh is `kW / 4`.
