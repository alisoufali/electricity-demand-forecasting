from datetime import UTC, datetime

import pandas as pd

from .io import to_markdown_table


def build_readme(
    ml_improvements: pd.DataFrame,
    recommended_models: pd.DataFrame,
    key_numbers: dict[str, object],
) -> str:
    """Build the portfolio README content.

    Args:
        ml_improvements: LightGBM-vs-baseline improvement summary.
        recommended_models: Practical recommended model table.
        key_numbers: Key project numbers used in prose.

    Returns:
        README markdown content.
    """
    return f"""# Electricity Demand Forecasting and Anomaly Detection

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

{to_markdown_table(ml_improvements)}


Additional project outcomes:

- Built a leakage-safe supervised feature matrix with
  **{key_numbers["feature_column_count"]} model features**.
- LightGBM beat the best baseline in
  **{key_numbers["ml_wins"]}/{key_numbers["ml_total"]}** WAPE
  comparisons.
- NHITS completed a lightweight CPU neural forecasting run and beat its
  internal baseline in
  **{key_numbers["neural_wins"]}/{key_numbers["neural_total"]}** WAPE
  comparisons.
- The anomaly layer generated
  **{key_numbers["candidate_anomaly_count"]} candidate anomalies for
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
"""


def build_project_report(
    ml_improvements: pd.DataFrame,
    neural_summary: pd.DataFrame,
    stage_summary: pd.DataFrame,
    anomaly_method_summary: pd.DataFrame,
    eda_findings: pd.DataFrame,
    key_numbers: dict[str, object],
) -> str:
    """Build the full project report content.

    Args:
        ml_improvements: LightGBM-vs-baseline improvement summary.
        neural_summary: Neural-vs-baseline summary table.
        stage_summary: Completed stage summary table.
        anomaly_method_summary: Anomaly method summary table.
        eda_findings: EDA key findings table.
        key_numbers: Key project numbers used in prose.

    Returns:
        Project report markdown content.
    """
    return f"""# Project Report — Electricity Demand Forecasting and Anomaly Detection

Generated: {datetime.now(UTC).isoformat()}

## Executive summary

This project builds an end-to-end time-series forecasting and
anomaly-detection workflow for high-frequency electricity consumption
data. It covers the full applied forecasting lifecycle: raw data
acquisition, data validation, exploratory seasonal analysis,
leakage-safe supervised feature engineering, baseline forecasting,
LightGBM machine-learning forecasting, classical statistical
forecasting, lightweight neural forecasting, and anomaly detection.

The strongest practical result is the LightGBM model. It beat the best
baseline in **{key_numbers["ml_wins"]}/{key_numbers["ml_total"]}** WAPE
comparisons on the native 15-minute evaluation grid.

## Dataset and data validation

The project uses the UCI ElectricityLoadDiagrams20112014 dataset, a
smart-meter-style electricity consumption dataset with 15-minute
observations and 370 anonymized client columns. Raw data is downloaded
with `scripts/fetch_data.py`, inspected with
`scripts/inspect_raw_data.py`, and converted into Parquet artifacts
with `scripts/build_processed_data.py`.

EDA and inspection found:

{to_markdown_table(eda_findings)}

## Workflow design

The project uses a hybrid notebook + script workflow:

- Notebooks are used for exploration, visual reasoning, and explaining modeling decisions.
- Scripts are used for reproducible stage artifacts.
- Reusable logic lives under `src/electricity_forecasting/`.

Completed stages:

{to_markdown_table(stage_summary)}

## Visual artifact index

The most useful figures for a quick portfolio review are:

- `reports/figures/aggregate_full_timeseries.png` — full aggregate
  demand history and scale.
- `reports/figures/aggregate_daily_profile.png` — daily seasonality.
- `reports/figures/aggregate_weekly_profile.png` — weekly seasonality.
- `reports/figures/ml_forecast_examples.png` — practical LightGBM forecast examples.
- `reports/figures/anomaly_forecast_examples.png` — anomaly candidates
  from forecast residuals.
- `reports/figures/neural_forecast_examples.png` — lightweight NHITS demonstration.

## Feature engineering

The supervised feature matrix uses explicit origin/target structure:

- `origin_ds`: timestamp where the forecast is made
- `target_ds`: timestamp being predicted
- `y_origin`: latest observed value at the forecast origin
- `y`: future target value
- `split`: chronological train/evaluation split

Features include origin calendar features, target calendar features,
cyclical calendar encodings, lags, and rolling-window statistics.
Rolling features are shifted before aggregation to avoid leakage.

The final feature matrix contains **{key_numbers["feature_column_count"]} feature columns**.

## Baseline forecasting

Baseline models include:

- last-value naive
- same-time-yesterday seasonal naive
- same-time-last-week seasonal naive
- rolling daily mean
- rolling weekly mean

Baselines are evaluated at 1-hour, 24-hour, and 7-day horizons. These
baselines are important because electricity demand has strong daily and
weekly seasonality.

## Machine-learning forecasting

The main practical model is LightGBM trained on leakage-safe lag,
rolling, and calendar features. Separate models are trained by series
group and horizon, which avoids forcing aggregate and client-level load
into a single scale-sensitive model.

LightGBM compared with the best baseline:

{to_markdown_table(ml_improvements)}

Interpretation: LightGBM is the recommended production-style model for
this portfolio project. It improves the baseline at every
aggregate/client horizon group and provides feature-importance
artifacts for explanation.

### Why LightGBM won

The strongest signal in this dataset is structured time dependence:
recent load, same-day behavior, same-week behavior, rolling local
level, and calendar position. LightGBM uses those leakage-safe
supervised features directly, handles nonlinear interactions between
them, and remains fast enough to train repeatedly on the native
15-minute grid. In contrast, the classical and neural modeling tracks
are intentionally scoped to selected hourly series for robustness and
portfolio demonstration, so they are best treated as supporting
evidence rather than the production-style recommendation.

## Classical statistical forecasting

statistical-modeling stage trains classical statistical models on
selected hourly series. SARIMAX and ETS are included as reference
methods. This stage demonstrates classical time-series modeling skill,
but it is intentionally scoped to selected series because full-panel
ARIMA/SARIMA over high-frequency client data would be slow and brittle.

## Neural forecasting

neural-forecasting stage runs NHITS with NeuralForecast on hourly
resampled selected series. This demonstrates modern neural forecasting
exposure while keeping runtime robust and CPU-friendly.

NHITS compared with its internal baseline:

{to_markdown_table(neural_summary)}

Interpretation: neural forecasting successfully runs end-to-end, but in
this lightweight configuration it should be framed as an experimental
demonstration rather than the strongest practical model.

## Anomaly detection

anomaly-detection stage detects candidate anomalies using:

- forecast residual robust z-scores
- rolling observed-value z-scores
- daily pattern-break scores

Anomaly method summary:

{to_markdown_table(anomaly_method_summary)}

These are candidate anomalies, not confirmed real-world faults. Since
client IDs are anonymized and no operational metadata is available,
detected events require domain review before being interpreted as
faults or true incidents.

## Final recommendation

For a job-application portfolio story, the most important project result is:

> A reproducible electricity demand forecasting pipeline was built on
> real smart-meter-style data. After validating the data and building
> strong seasonal baselines, a leakage-safe LightGBM feature model
> improved WAPE across all aggregate and client forecasting horizons.
> The project also includes classical statistical forecasting, neural
> forecasting, and residual-based anomaly detection for a complete
> time-series analytics workflow.

## Limitations

- The data is anonymized, so there are no customer metadata, weather
  features, holiday calendars, tariffs, or operational labels.
- The anomaly detector produces candidate anomalies only.
- Statistical and neural models are evaluated on selected hourly
  series, not the full 15-minute panel.
- Neural forecasting is deliberately lightweight to keep the project
  robust on CPU and Python 3.13.

## Future work

- Add weather and calendar covariates.
- Add probabilistic forecasts and prediction intervals.
- Add richer rolling-origin backtesting.
- Add dashboard outputs for forecast and anomaly review.
- Try TFT/PatchTST after confirming runtime and GPU support.
"""


def build_final_model_report(
    final_comparison: pd.DataFrame,
    recommended_models: pd.DataFrame,
    ml_improvements: pd.DataFrame,
    neural_summary: pd.DataFrame,
) -> str:
    """Build the final model-focused report content.

    Args:
        final_comparison: Final model comparison table.
        recommended_models: Practical recommendation table.
        ml_improvements: LightGBM-vs-baseline improvement summary.
        neural_summary: Neural-vs-baseline summary table.

    Returns:
        Model report markdown content.
    """
    best_within_scope = final_comparison[final_comparison["is_best_within_scope"]].copy()
    selected_columns = [
        "comparison_scope",
        "series_group",
        "horizon_label",
        "stage",
        "model_family",
        "model",
        "wape",
        "mae",
        "rmse",
        "n_obs",
    ]
    return f"""# Final Model Report

Generated: {datetime.now(UTC).isoformat()}

## Practical recommendation

Use the LightGBM supervised forecasting model as the practical project
recommendation. It is evaluated on the native 15-minute supervised
feature matrix and beats the best baseline for every aggregate/client
horizon group.

Recommended native-grid models:

{
        to_markdown_table(
            recommended_models.rename(
                columns={
                    "series_group": "Series group",
                    "horizon_label": "Horizon",
                    "stage": "Stage",
                    "model_family": "Family",
                    "model": "Model",
                    "wape": "WAPE (%)",
                    "mae": "MAE",
                    "rmse": "RMSE",
                    "n_obs": "Rows",
                    "model_role": "Role",
                }
            )
        )
    }

## LightGBM vs best baseline

{to_markdown_table(ml_improvements)}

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

{to_markdown_table(best_within_scope[selected_columns])}

## Neural forecasting note

NHITS completed successfully and provides evidence of modern neural
forecasting exposure. It should be presented as a lightweight
experiment, not the main production recommendation.

{to_markdown_table(neural_summary)}

## Interpretation guidance

- WAPE is the primary ranking metric because many client-level readings are near zero.
- MAE/RMSE remain useful for absolute-error interpretation.
- Native 15-minute LightGBM results, hourly selected-series classical
  results, and hourly selected-series neural results are reported in
  separate comparison scopes.
- Advanced models are only useful when they beat strong seasonal
  baselines or provide a clear interpretability/runtime tradeoff.
"""


def build_job_application_summary(ml_improvements: pd.DataFrame) -> str:
    """Build a concise job-application project summary.

    Args:
        ml_improvements: LightGBM-vs-baseline improvement summary.

    Returns:
        Markdown content with reusable application text.
    """
    best_improvement = ml_improvements["Relative WAPE improvement (%)"].max()
    return f"""# Job-Application Project Summary

## Short version

I built an end-to-end electricity demand forecasting and
anomaly-detection project using high-frequency smart-meter consumption
data. The project covers data downloading, validation, EDA,
leakage-safe lag/rolling feature engineering, baseline forecasting,
LightGBM forecasting, ARIMA/SARIMA-style statistical modeling, NHITS
neural forecasting, and residual-based anomaly detection.

## Version to send with CV

I built a portfolio project on high-frequency electricity consumption
forecasting using the UCI ElectricityLoadDiagrams20112014 smart-meter
dataset. The workflow includes raw data ingestion, validation,
seasonal EDA, leakage-safe lag and rolling-window feature engineering,
chronological evaluation, baseline forecasting, LightGBM
machine-learning forecasting, classical statistical forecasting,
lightweight NHITS neural forecasting, and residual-based anomaly
detection. The strongest practical model was a LightGBM supervised
forecaster, which improved WAPE over the best seasonal/naive baseline
across all aggregate and selected-client horizon groups, with up to
**{best_improvement:.1f}%** relative WAPE improvement in the evaluated
groups. I documented the assumptions, metrics, reports, model
comparisons, and limitations in reproducible scripts and notebooks.

## Interview talking points

- I used chronological validation rather than random train/test splits.
- I built baselines first, especially seasonal naive baselines, because
  electricity demand has strong daily and weekly patterns.
- I used WAPE alongside MAE/RMSE because client-level series can
  contain near-zero readings.
- I separated aggregate and client-level modeling to avoid scale issues.
- I used LightGBM as the practical model and NHITS as a lightweight
  neural forecasting demonstration.
- I treated anomaly outputs as candidates requiring domain review, not confirmed incidents.
"""
