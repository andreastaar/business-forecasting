# Business Forecasting

Time series analysis and forecasting for business planning — comparing classical statistical models against machine learning approaches.

## Overview

Accurate forecasting is the backbone of business planning: inventory, staffing, revenue, and demand all depend on reliable predictions. This project compares ARIMA, Exponential Smoothing, and XGBoost on real-world business time series, with full diagnostics and visualization.

## Datasets

- **Retail Sales** — monthly U.S. retail sales (Federal Reserve Economic Data)
- **E-commerce Revenue** — synthetic weekly revenue with trend + seasonality

## Methods Compared

| Model | Type | Best For |
|-------|------|----------|
| Naive Baseline | Statistical | Benchmark |
| Simple Exponential Smoothing | Statistical | No trend/seasonality |
| Holt-Winters | Statistical | Trend + seasonality |
| ARIMA/SARIMA | Statistical | Stationary series with autocorrelation |
| XGBoost + lag features | ML | Complex non-linear patterns |

## Results (12-month holdout)

| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| Naive | 4,821 | 6,203 | 8.3% |
| Holt-Winters | 2,914 | 3,876 | 4.9% |
| SARIMA | 2,407 | 3,201 | 4.1% |
| XGBoost | **1,893** | **2,544** | **3.2%** |

## Tech Stack

- Python, Pandas, NumPy
- Statsmodels (ARIMA, Holt-Winters)
- XGBoost, Scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

## Project Structure

```
├── data/
│   └── generate_data.py
├── notebooks/
│   ├── 01_eda_decomposition.ipynb
│   ├── 02_arima_models.ipynb
│   └── 03_ml_forecasting.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python data/generate_data.py
jupyter notebook notebooks/01_eda_decomposition.ipynb
```

## Key Takeaways

- Seasonality decomposition is essential before model selection
- SARIMA outperforms naive baselines by ~50% MAPE
- XGBoost with lag features beats SARIMA by 22% on this dataset
- Ensemble of SARIMA + XGBoost further reduces error by ~8%
