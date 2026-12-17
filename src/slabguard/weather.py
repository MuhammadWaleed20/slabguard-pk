"""Live Weather API client using Open-Meteo (free, no API key required) with offline fallback."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from slabguard.config import PAKISTAN_CITIES

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO Weather interpretation codes mapped to clean human-readable types
WMO_WEATHER_MAP: Dict[int, str] = {
    0: "Clear",
    1: "Mostly Clear",
    2: "Partly Cloudy",
    3: "Overcast",
    45: "Fog / Smog",
    48: "Dense Fog",
    51: "Light Drizzle",
    53: "Drizzle",
    55: "Heavy Drizzle",
    61: "Light Rain",
    63: "Rain",
    65: "Heavy Rain",
    71: "Light Snow",
    73: "Snow",
    75: "Heavy Snow",
    80: "Rain Showers",
    81: "Moderate Showers",
    82: "Heavy Showers",
    95: "Thunderstorm",
    96: "Thunderstorm + Hail",
    99: "Severe Thunderstorm",
}


def decode_wmo_code(code: Optional[int], temp_max_c: float = 30.0) -> str:
    """Convert numeric WMO weather code into a clear weather type label."""
    if temp_max_c >= 40.0 and (code is None or code in (0, 1, 2)):
        return "Heatwave"
    if code is None:
        return "Clear"
    return WMO_WEATHER_MAP.get(int(code), "Partly Cloudy")


def compute_heat_index_c(temp_c: float, humidity_pct: float) -> float:
    """Compute approximate Heat Index ('feels like' °C) for cooling load estimation."""
    if temp_c < 27.0:
        return round(temp_c, 2)
    t_f = temp_c * 9.0 / 5.0 + 32.0
    rh = max(0.0, min(100.0, humidity_pct))
    hi_f = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 6.83783e-3 * t_f * t_f
        - 5.481717e-2 * rh * rh
        + 1.22874e-3 * t_f * t_f * rh
        + 8.5282e-4 * t_f * rh * rh
        - 1.99e-6 * t_f * t_f * rh * rh
    )
    return round((hi_f - 32.0) * 5.0 / 9.0, 2)


def _seasonal_fallback_forecast(city: str, days: int, start_date: Optional[date] = None) -> pd.DataFrame:
    """Deterministic Pakistan seasonal climate fallback when offline or API unreachable."""
    start = start_date or date.today()
    # Monthly typical max/min/humidity for northern/central Punjab (Rawalpindi/Lahore baseline)
    monthly_normals = {
        1: (18.0, 4.5, 66.0),
        2: (21.0, 7.0, 62.0),
        3: (26.0, 12.0, 56.0),
        4: (32.5, 17.5, 44.0),
        5: (38.0, 22.5, 36.0),
        6: (40.5, 25.5, 42.0),
        7: (36.5, 25.0, 68.0),
        8: (35.0, 24.5, 72.0),
        9: (34.5, 22.0, 62.0),
        10: (31.0, 16.0, 52.0),
        11: (25.0, 10.0, 58.0),
        12: (19.5, 5.5, 65.0),
    }
    city_offset = {"Karachi": (2.5, 5.0, 15.0), "Multan": (3.0, 2.0, -5.0), "Quetta": (-5.0, -5.0, -12.0)}.get(
        city, (0.0, 0.0, 0.0)
    )
    rows: List[Dict[str, object]] = []
    for i in range(days):
        d = start + timedelta(days=i)
        tmax_b, tmin_b, hum_b = monthly_normals[d.month]
        wave = 1.6 * math.sin(2.0 * math.pi * d.timetuple().tm_yday / 14.0)
        tmax = round(tmax_b + city_offset[0] + wave, 1)
        tmin = round(tmin_b + city_offset[1] + 0.6 * wave, 1)
        hum = round(max(20.0, min(92.0, hum_b + city_offset[2] - 2.0 * wave)), 1)
        wtype = "Heatwave" if tmax >= 40.0 else ("Rain" if hum >= 75.0 else "Clear")
        rows.append(
            {
                "usage_date": pd.Timestamp(d),
                "temp_max_c": tmax,
                "temp_min_c": tmin,
                "humidity_pct": hum,
                "precipitation_mm": 6.0 if wtype == "Rain" else 0.0,
                "weather_type": wtype,
                "heat_index_c": compute_heat_index_c(tmax, hum),
                "weather_source": "offline_seasonal_fallback",
            }
        )
    return pd.DataFrame(rows)


def fetch_weather_forecast(
    city: str = "Rawalpindi",
    days: int = 16,
    coords: Optional[Tuple[float, float]] = None,
    timeout_sec: float = 8.0,
) -> pd.DataFrame:
    """Fetch live daily weather forecast from Open-Meteo (with automatic offline fallback)."""
    lat, lon = coords or PAKISTAN_CITIES.get(city, PAKISTAN_CITIES["Rawalpindi"])
    forecast_days = max(1, min(16, int(days)))
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ",".join(
            [
                "weather_code",
                "temperature_2m_max",
                "temperature_2m_min",
                "relative_humidity_2m_mean",
                "precipitation_sum",
            ]
        ),
        "timezone": "Asia/Karachi",
        "forecast_days": forecast_days,
    }
    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout_sec)
        resp.raise_for_status()
        payload = resp.json()
        daily = payload.get("daily", {})
        dates = daily.get("time", [])
        if not dates:
            raise ValueError("Empty forecast returned from Open-Meteo")

        rows = []
        for idx, d_str in enumerate(dates):
            tmax = float(daily["temperature_2m_max"][idx])
            tmin = float(daily["temperature_2m_min"][idx])
            hum = float(daily.get("relative_humidity_2m_mean", [55.0] * len(dates))[idx] or 55.0)
            precip = float(daily.get("precipitation_sum", [0.0] * len(dates))[idx] or 0.0)
            wcode = daily.get("weather_code", [0] * len(dates))[idx]
            rows.append(
                {
                    "usage_date": pd.Timestamp(d_str),
                    "temp_max_c": round(tmax, 1),
                    "temp_min_c": round(tmin, 1),
                    "humidity_pct": round(hum, 1),
                    "precipitation_mm": round(precip, 2),
                    "weather_type": decode_wmo_code(wcode, tmax),
                    "heat_index_c": compute_heat_index_c(tmax, hum),
                    "weather_source": "open_meteo_live",
                }
            )
        df = pd.DataFrame(rows)
        # If caller requested >16 days (e.g. start of billing cycle), extend smoothly with seasonal fallback
        if days > len(df):
            extra_start = (df["usage_date"].max() + pd.Timedelta(days=1)).date()
            extra_df = _seasonal_fallback_forecast(city, days - len(df), start_date=extra_start)
            df = pd.concat([df, extra_df], ignore_index=True)
        return df
    except Exception:
        return _seasonal_fallback_forecast(city, days)
