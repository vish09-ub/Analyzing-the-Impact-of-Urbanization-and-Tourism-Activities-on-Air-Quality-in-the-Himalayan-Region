# Analyzing-the-Impact-of-Urbanization-and-Tourism-Activities-on-Air-Quality-in-the-Himalayan-Region
# Analyzing the Impact of Urbanization and Tourism Activities on Air Quality in the Himalayan Region

A machine learning and time-series study of PM2.5 pollution dynamics across seven Himalayan and northeastern Indian states, comparing five forecasting models and evaluating policy scenarios for pollution mitigation.

## Overview

Mountain air quality in the Himalayas is deteriorating due to a combination of tourism-driven traffic, expanding urban infrastructure, and valley geography that traps pollutants. This project analyzes four years of hourly air quality data to understand what drives PM2.5 (fine particulate matter) spikes in this region and to forecast future pollution levels under different policy scenarios.

Rather than relying on a single modeling approach, five distinct forecasting methods are benchmarked against each other — tree-based ensembles, gradient boosting, classical statistical time-series models, and a decomposition-based model — to identify which approach best captures hourly volatility versus daily/seasonal trends.

## Dataset

| Attribute | Detail |
|---|---|
| Source | Central Pollution Control Board (CPCB), India |
| Monitoring stations | 21 stations |
| Geographic coverage | 7 states — Himachal Pradesh, Uttarakhand, Sikkim, Arunachal Pradesh, Assam, Manipur, West Bengal |
| Time range | March 2019 – March 2023 (4 years) |
| Total hourly readings | 241,019 |
| Pollutants measured | 8 (PM2.5, PM10, NO, NO2, NOx, SO2, CO, O₃) |
| Meteorological variables | 5 (Relative Humidity, Wind Speed, Wind Direction, Solar Radiation, Rainfall) |
| Final dataset shape | 241,019 rows × 40 columns (post feature engineering) |

### Preprocessing steps
- Standardized column names (lowercase, underscore-separated)
- Forced datetime parsing with error flagging
- Removed duplicate timestamp entries
- Dropped columns with >70% missing values
- Removed physically impossible readings (e.g., negative concentrations)
- Winsorized outliers (trimmed between 1st–99th percentile)
- Gap-filled short missing spans (<6 hours) in PM2.5 via time-based interpolation

## Feature Engineering

31 engineered features were derived from the raw variables, including:
- **Lag features**: PM2.5 values from 1 hour up to 24 hours prior
- **Rolling averages**: 12h, 24h, 48h+ moving windows
- **Temporal encodings**: hour of day, day, month, and categorical season (winter/spring/monsoon/autumn)
- **Tourism indicator**: binary flag for peak visitor periods
- **Station encoding**: categorical station IDs converted to numeric labels

All features were standardized (z-score scaling) prior to training distance-based models, with scaling parameters fit only on the training split to avoid data leakage.

## Data Splitting

Chronological (not random) split to preserve the forecasting task:
- **Training**: 80% — 192,815 samples (Mar 2019 – Dec 2022)
- **Testing**: 20% — 48,204 samples (Dec 2022 – Mar 2023)

## Models Implemented

| Model | Type | Key Configuration |
|---|---|---|
| Random Forest | Ensemble (bagging) | 200 trees, max depth 15, min samples split 5, min leaf 2 |
| XGBoost | Gradient boosting | 500 trees, learning rate 0.05, max depth 6, 80% row/column subsampling, early stopping (30 rounds) |
| LightGBM | Gradient boosting (leaf-wise) | 1000 trees, learning rate 0.05, max depth 8, max 63 leaves, early stopping (30 rounds) |
| Prophet | Decomposition (trend + seasonality + holidays) | Multiplicative seasonality, custom ~91.3-day monsoon cycle, tourist-season spike terms, daily-aggregated data |
| SARIMA | Classical statistical | SARIMA(1,1,1)(1,1,1,12) on monthly-aggregated PM2.5, 43 months train / 6 months test |

A deep learning approach (Bi-LSTM/GRU) was also tested but excluded from the final comparison due to poor performance (R² = −0.155), as it struggled with discontinuities across 21 independently-sited monitoring stations.

## Results

### Model performance (test set)

| Model | RMSE (µg/m³) | MAE (µg/m³) | R² | Data Granularity |
|---|---|---|---|---|
| **XGBoost** | 32.309 | 21.144 | **0.755** (best) | Hourly (raw) |
| LightGBM | 32.498 | 21.108 | 0.752 | Hourly (raw) |
| Random Forest | 34.005 | 21.593 | 0.729 | Hourly (raw) |
| **Prophet** | **21.149** (best) | **15.639** (best) | 0.424 | Daily (aggregated) |
| SARIMA | 23.034 | 17.075 | −0.179 | Monthly (aggregated) |

**Key takeaway:** XGBoost best explains hourly variance (75.5%), while Prophet produces the lowest absolute error on smoother daily-aggregated data. The two aren't directly comparable due to different data granularities — each serves a different forecasting use case.

### Top predictive features
Random Forest and XGBoost independently converged on the same top predictors:
1. `pm25_roll_6h` — 6-hour rolling average of PM2.5
2. `pm25_lag_1h` — PM2.5 value one hour prior
3. `pm10` — coarse particulate matter (traffic/construction proxy)
4. CO (carbon monoxide) — traffic and biomass burning proxy

This indicates strong pollution **persistence**: once PM2.5 rises, it tends to stay elevated until weather conditions change.

### Seasonal patterns

| Season | Mean PM2.5 (µg/m³) | Interpretation |
|---|---|---|
| Winter (Dec–Feb) | 75.55 | Cold air traps pollutants in valleys |
| Spring (Mar–May) | 43.43 | Tourist season, dry conditions |
| Monsoon (Jun–Sep) | 18.18 | Rainfall washes out pollutants |
| Autumn (Oct–Nov) | 35.03 | Post-monsoon recovery |

- Winter PM2.5 exceeds India's NAAQS safety standard (60 µg/m³) by **25%**.
- Winter levels are **316% higher** than monsoon levels (ratio of 4.16x) — a far larger seasonal swing than typical urban areas, attributed to valley geography restricting air mixing.

### Policy scenario projections (Prophet 2-year forecast)

| Scenario | Assumption | 2-Yr Avg PM2.5 | % Change |
|---|---|---|---|
| A: No Action | Business-as-usual (+1.5%/month) | 18.28 µg/m³ | Baseline |
| B: Moderate | Eco-tourism limits, green transport | 16.36 µg/m³ | −10.5% |
| C: Strict | EV adoption, construction caps | 14.82 µg/m³ | −18.9% |

Even under the strictest modeled interventions, winter pollution is projected to continue breaching safety standards — suggesting that local/regional policy alone is insufficient and that broader, cross-regional emission strategies may be required.

## Key Findings

1. Winter PM2.5 exceeds national safety standards by 25% and is 316% higher than monsoon-season levels.
2. PM10 and CO are the strongest pollution drivers, pointing to vehicle traffic and biomass burning as primary sources.
3. Lag and rolling-average features dominate predictive importance, showing pollution persistence that requires sustained (not short-term) interventions.
4. Tree-based ensemble models outperform deep learning on this multi-station dataset; alignment between model structure and data structure mattered more than model complexity.
5. Even strict policy interventions (EV adoption, construction caps) only reduce projected PM2.5 by ~19% — insufficient alone to meet standards in winter.

## Technology Stack

- **Language**: Python 3
- **ML/Modeling**: scikit-learn 1.x, XGBoost 1.7, LightGBM 3.3, Facebook Prophet, statsmodels (SARIMAX)
- **Data handling**: pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **(Explored, not used in final results)**: TensorFlow 2.18 / tf-keras for Bi-LSTM/GRU

## Evaluation Metrics

- **RMSE** (Root Mean Square Error) — penalizes large errors; suited to meteorological prediction
- **MAE** (Mean Absolute Error) — robust to outliers, in original µg/m³ units
- **R²** (Coefficient of Determination) — proportion of variance explained

## References

1. M. Murmu, A. Roy, H. Karnatak, P. Chauhan, "Impact of Forest Fire Emissions on Air Quality over the Western Himalayan Region," *International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences*, 2022.
2. R. Sharma et al., "Inferring Air Pollution from Air Quality Index by Different Geographical Areas in India," *Environmental Monitoring and Assessment*, 2019.
3. I. Dawar et al., "Predicting Air Quality Index Using Machine Learning Techniques: A Case Study of Dehradun," *Natural Hazards Journal*, 2024.
4. G. Ke, Q. Meng, T. Finley, et al., "LightGBM: A Fast, Distributed, High-Performance Gradient Boosting Framework," *NeurIPS*, 2017, pp. 3149–3157.
5. S. J. Taylor, B. Letham, "Forecasting at Scale," *The American Statistician*, vol. 72, no. 1, pp. 37–45, 2018.
6. Ministry of Environment, Forest and Climate Change, "National Ambient Air Quality Standards," Government of India, New Delhi, 2019.
7. Q. Yang, X. Zhang, W. Dai, Y. Liu, "Transfer Learning in Machine Learning Research: A Survey," *Journal of Machine Learning Research*, vol. 26, no. 1, pp. 1–40, 2020.

---

*Source document: Analyzing_the_Impact_of_Urbanization_and_Tourism_Activities_on_Air_Quality_in_the_Himalayan_Region.docx*
