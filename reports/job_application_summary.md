# Job-Application Project Summary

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
**45.8%** relative WAPE improvement in the evaluated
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
