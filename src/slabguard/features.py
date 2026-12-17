"""Pure tabular feature engineering for weather-driven electricity forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from slabguard.weather import compute_heat_index_c

FEATURE_COLUMNS = [
    "temp_max_c",
    "temp_min_c",
    "temp_range_c",
    "humidity_pct",
    "heat_index_c",
    "cooling_degree_days",
    "heating_degree_days",
    "precipitation_mm",
    "is_rainy",
    "is_heatwave",
    "day_of_week",
    "is_weekend",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    "lag_1_units",
    "lag_2_units",
    "lag_7_units",
    "rolling_3d_mean",
    "rolling_7d_mean",
    "rolling_7d_std",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create rich weather, calendar, and habit-lag features without data leakage."""
    data = df.copy()
    data["usage_date"] = pd.to_datetime(data["usage_date"])
    data = data.sort_values("usage_date").reset_index(drop=True)

    # Weather physics features (directly capture AC / air-cooler / heater triggers)
    data["temp_range_c"] = data["temp_max_c"] - data["temp_min_c"]
    if "heat_index_c" not in data.columns:
        data["heat_index_c"] = [
            compute_heat_index_c(float(t), float(h))
            for t, h in zip(data["temp_max_c"], data["humidity_pct"])
        ]

    mean_temp = (data["temp_max_c"] + data["temp_min_c"]) / 2.0
    # Cooling Degree Days: AC/cooler kicks in above 24°C average
    data["cooling_degree_days"] = np.maximum(0.0, mean_temp - 24.0)
    # Heating Degree Days: electric heater/geyser kicks in below 15°C average
    data["heating_degree_days"] = np.maximum(0.0, 15.0 - mean_temp)

    precip = data.get("precipitation_mm", pd.Series(0.0, index=data.index)).fillna(0.0)
    data["precipitation_mm"] = precip
    weather_series = data.get("weather_type", pd.Series("Clear", index=data.index)).astype(str)
    data["is_rainy"] = ((precip > 1.0) | weather_series.str.contains("Rain|Shower|Storm", case=False)).astype(int)
    data["is_heatwave"] = ((data["temp_max_c"] >= 40.0) | (weather_series == "Heatwave")).astype(int)

    # Calendar & cyclical encodings (Pakistan weekend: Saturday/Sunday)
    data["day_of_week"] = data["usage_date"].dt.dayofweek
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    month = data["usage_date"].dt.month
    data["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    data["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    data["dow_sin"] = np.sin(2.0 * np.pi * data["day_of_week"] / 7.0)
    data["dow_cos"] = np.cos(2.0 * np.pi * data["day_of_week"] / 7.0)

    # Strictly causal lag features (shifted by >= 1 day so today never leaks into itself)
    if "units_kwh" in data.columns:
        units = data["units_kwh"].astype(float)
        data["lag_1_units"] = units.shift(1)
        data["lag_2_units"] = units.shift(2)
        data["lag_7_units"] = units.shift(7)
        data["rolling_3d_mean"] = units.shift(1).rolling(window=3, min_periods=1).mean()
        data["rolling_7d_mean"] = units.shift(1).rolling(window=7, min_periods=1).mean()
        data["rolling_7d_std"] = units.shift(1).rolling(window=7, min_periods=2).std().fillna(0.5)
    else:
        for col in ["lag_1_units", "lag_2_units", "lag_7_units", "rolling_3d_mean", "rolling_7d_mean"]:
            data[col] = 6.0
        data["rolling_7d_std"] = 0.8

    return data
