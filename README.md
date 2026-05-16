# Electricity Demand Forecasting and Anomaly Detection

End-to-end electricity demand forecasting and anomaly detection project
using high-frequency smart-meter time-series data. The project
demonstrates data validation, exploratory analysis, leakage-safe feature
engineering, baseline forecasting, LightGBM supervised forecasting,
classical statistical models, neural forecasting, residual-based anomaly
detection, and reproducible reporting.

## Why this project exists

This repository was built as a portfolio-grade time-series forecasting
project for an energy forecasting / smart-meter analytics role. It is
intentionally organized as a hybrid workflow:

- **Notebooks** show the analysis process and experiment reasoning.
- **Scripts** generate reproducible artifacts for each stage.
- **`src/electricity_forecasting/` modules** hold reusable logic
  promoted from the notebooks and scripts.

## Dataset

Primary dataset: **UCI ElectricityLoadDiagrams20112014**.

- Domain: electricity consumption / smart-meter time series
- Frequency: 15-minute intervals
- Raw format: wide text file, semicolon-separated, decimal comma
- Expected clients: 370 meters
- Download script: `scripts/fetch_data.py`

Raw and processed data are intentionally not committed. Recreate them
locally with the commands below.

## Project workflow

This project is organized as a reproducible applied forecasting
workflow. Use the scripts to regenerate canonical artifacts and use the
notebooks for analysis narratives and visual exploration. The main
workflow stages are raw data download, raw data inspection, processed
Parquet construction, EDA, baseline forecasting, feature engineering,
LightGBM forecasting, statistical forecasting, anomaly detection,
neural forecasting, and final reporting.

## Final result summary

The strongest practical model in this project is **LightGBM with
leakage-safe lag, rolling-window, and calendar features**. It
outperformed the best baseline by WAPE across all aggregate/client
horizon groups in the full native 15-minute evaluation.

| Series group   | Horizon   | ML model                 |   ML WAPE (%) | Best baseline     |   Baseline WAPE (%) |   Relative WAPE improvement (%) |
|:---------------|:----------|:-------------------------|--------------:|:------------------|--------------------:|--------------------------------:|
| aggregate      | 1_hour    | lightgbm_global_by_group |          2.58 | seasonal_naive_1d |                4.77 |                           45.84 |
| aggregate      | 24_hours  | lightgbm_global_by_group |          3.97 | last_value        |                4.77 |                           16.78 |
| aggregate      | 7_days    | lightgbm_global_by_group |          5.43 | last_value        |                6.27 |                           13.42 |
| client         | 1_hour    | lightgbm_global_by_group |          8.63 | seasonal_naive_1d |               10.47 |                           17.59 |
| client         | 24_hours  | lightgbm_global_by_group |          9.62 | last_value        |               10.47 |                            8.11 |
| client         | 7_days    | lightgbm_global_by_group |         10.88 | last_value        |               12.07 |                            9.86 |


Additional project outcomes:

- Built a leakage-safe supervised feature matrix with
  **32 model features**.
- LightGBM beat the best baseline in
  **6/6** WAPE
  comparisons.
- NHITS completed a lightweight CPU neural forecasting run and beat its
  internal baseline in
  **1/6** WAPE
  comparisons.
- The anomaly layer generated
  **10000 candidate anomalies for
  review** from forecast residuals, rolling observed-value z-scores,
  and daily pattern-break detection; these are not confirmed
  operational faults.

## Why LightGBM won

LightGBM is the best practical model here because the dataset has
strong, repeated temporal structure that tree models can exploit from
leakage-safe lag, rolling-window, and calendar features. The model
learns corrections beyond strong seasonal baselines while staying fast
enough for repeated experiments on the native 15-minute grid. It also
produces feature-importance artifacts, which makes the portfolio story
easier to explain than a black-box neural model that does not clearly
outperform the baseline in this lightweight setup.

## Architecture diagram

```mermaid
flowchart LR
    Raw[UCI raw text data] --> Inspect[Raw inspection]
    Raw --> Processed[Processed Parquet artifacts]
    Processed --> EDA[Seasonality and data-quality EDA]
    Processed --> Baselines[Seasonal and naive baselines]
    Processed --> Features[Leakage-safe supervised features]
    Features --> LGBM[LightGBM forecasting]
    Processed --> Statistical[SARIMAX and ETS references]
    Processed --> Neural[NHITS neural demonstration]
    LGBM --> Anomalies[Residual-based anomaly candidates]
    Baselines --> Reports[Final reports and tables]
    LGBM --> Reports
    Statistical --> Reports
    Neural --> Reports
    Anomalies --> Reports
```

## Project structure

```text
electricity-demand-forecasting/
├── notebooks/                     # Clean analysis and experiment notebooks
├── scripts/                       # Reproducible stage runners
├── src/electricity_forecasting/    # Reusable project modules
├── reports/                       # Generated reports, figures, tables, manifests
├── README.md
└── PROJECT_REPORT.md
```

## Reproducibility commands

Install system downloader dependency:

```bash
sudo apt install aria2
```

Create/install the Python environment:

```bash
uv sync
```

The shareable archive intentionally omits `uv.lock`; run `uv sync` or
`uv lock` locally to generate a clean lock file from your configured
public package index before publishing or deploying.

Download and prepare data:

```bash
uv run python scripts/fetch_data.py --overwrite --remove-zip
uv run python scripts/inspect_raw_data.py --overwrite
uv run python scripts/build_processed_data.py --overwrite
```

Run the full analysis/modeling pipeline:

```bash
uv run python scripts/run_eda.py --overwrite
uv run python scripts/run_baselines.py --overwrite
uv run python scripts/build_features.py --overwrite
uv run python scripts/run_ml_forecasting.py --overwrite
uv run python scripts/run_statistical_models.py --overwrite
uv run python scripts/run_anomaly_detection.py --overwrite
uv run python scripts/run_neural_forecasting.py --overwrite
uv run python scripts/build_final_report.py --overwrite
```

The neural stage defaults to CPU for robustness. This avoids CUDA
compatibility issues on older GPUs while still demonstrating
NeuralForecast/NHITS usage.

## Key artifacts

- Final project report: `PROJECT_REPORT.md`
- Final model report: `reports/final_model_report.md`
- Final model comparison: `reports/tables/final_model_comparison.csv`
- LightGBM comparison: `reports/tables/ml_baseline_comparison.csv`
- Anomaly candidates: `reports/tables/anomalies.csv`
- EDA report: `reports/eda_report.md`
- Feature report: `reports/feature_engineering_report.md`

## Visual preview

![Aggregate daily profile](reports/figures/aggregate_daily_profile.png)

![LightGBM forecast examples](reports/figures/ml_forecast_examples.png)

![Candidate anomaly examples](reports/figures/anomaly_forecast_examples.png)

## Visual artifact index

- `reports/figures/aggregate_full_timeseries.png` — full aggregate
  demand history and scale.
- `reports/figures/aggregate_daily_profile.png` — average intraday load shape.
- `reports/figures/aggregate_weekly_profile.png` — weekly seasonality pattern.
- `reports/figures/ml_forecast_examples.png` — LightGBM forecast
  examples on the evaluation period.
- `reports/figures/anomaly_forecast_examples.png` — forecast residual
  anomalies and review candidates.
- `reports/figures/neural_forecast_examples.png` — lightweight NHITS
  demonstration outputs.

## Modeling notes

The project uses chronological validation only. Random splits are
avoided because they would leak future time information into the
training process. Percentage metrics use zero-safe handling, and WAPE
is emphasized because many client-level series contain near-zero
periods.

## Limitations

- The UCI client IDs are anonymized, so detected anomalies are
  candidate behavioral/model-residual anomalies rather than confirmed
  operational faults.
- Neural forecasting is intentionally lightweight and CPU-friendly; it
  is included to demonstrate capability, not to replace the stronger
  LightGBM model.
- External weather, holiday, tariff, and calendar-event covariates are not included yet.

## Future work

- Add weather and holiday covariates.
- Add probabilistic prediction intervals.
- Add richer backtesting windows.
- Build a small dashboard for forecast and anomaly review.
- Extend neural forecasting with TFT or PatchTST if runtime and GPU
  compatibility are suitable.
