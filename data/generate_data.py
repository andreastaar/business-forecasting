import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
Path("data").mkdir(exist_ok=True)

# Monthly retail sales with trend + seasonality (mimics FRED retail data)
months = pd.date_range("2015-01", "2024-12", freq="MS")
n = len(months)
trend = np.linspace(400_000, 650_000, n)
seasonal = 30_000 * np.sin(2 * np.pi * (np.arange(n) % 12 - 10) / 12)
# Covid dip
covid_dip = np.where((months >= "2020-03") & (months <= "2020-05"), -80_000, 0)
noise = np.random.normal(0, 8_000, n)
sales = trend + seasonal + covid_dip + noise

df_monthly = pd.DataFrame({"date": months, "retail_sales_usd": sales.clip(0).astype(int)})
df_monthly.to_csv("data/retail_sales_monthly.csv", index=False)

# Weekly e-commerce with stronger seasonality
weeks = pd.date_range("2022-01-03", "2024-12-30", freq="W")
n_w = len(weeks)
trend_w = np.linspace(50_000, 95_000, n_w)
seasonal_w = 12_000 * np.sin(2 * np.pi * (np.arange(n_w) % 52 - 44) / 52)
promo_boost = np.where(np.random.random(n_w) < 0.08, np.random.uniform(5_000, 20_000, n_w), 0)
noise_w = np.random.normal(0, 3_000, n_w)
revenue = trend_w + seasonal_w + promo_boost + noise_w

df_weekly = pd.DataFrame({"date": weeks, "revenue_usd": revenue.clip(0).astype(int)})
df_weekly.to_csv("data/ecommerce_weekly.csv", index=False)

print(f"Generated {len(df_monthly)} monthly + {len(df_weekly)} weekly records")
