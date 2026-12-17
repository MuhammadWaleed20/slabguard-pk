"""Realistic 2-year Pakistani household electricity + weather dataset generator for cold-start training."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from slabguard.weather import compute_heat_index_c


def generate_pakistani_household_dataset(
    days: int = 730,
    end_date: Optional[date] = None,
    seed: int = 42,
    base_load_kwh: float = 4.2,
) -> pd.DataFrame:
    """Generate realistic daily kWh + weather history for a Pakistani household (~130–280 units/month).

    Captures:
    - Summer cooling spikes (May–September AC/air-cooler usage driven by heat index)
    - Monsoon humidity effects (July–August)
    - Winter heating/geyser bumps (December–February)
    - Weekend bumps (Saturday/Sunday more people at home)
    - Occasional realistic anomaly spikes (guests, heavy ironing, faulty fridge/AC)
    """
    rng = np.random.default_rng(seed)
    end = end_date or date.today()
    start = end - timedelta(days=days - 1)

    monthly_climate = {
        1: (18.0, 4.5, 66.0, 0.12),
        2: (21.0, 7.0, 62.0, 0.14),
        3: (26.5, 12.0, 56.0, 0.15),
        4: (32.5, 17.5, 44.0, 0.10),
        5: (38.0, 22.5, 36.0, 0.06),
        6: (40.5, 25.5, 42.0, 0.10),
        7: (36.5, 25.0, 68.0, 0.30),
        8: (35.0, 24.5, 72.0, 0.28),
        9: (34.5, 22.0, 62.0, 0.14),
        10: (31.0, 16.0, 52.0, 0.06),
        11: (25.0, 10.0, 58.0, 0.05),
        12: (19.5, 5.5, 65.0, 0.08),
    }

    rows = []
    prev_units = base_load_kwh
    for i in range(days):
        d = start + timedelta(days=i)
        tmax_m, tmin_m, hum_m, rain_prob = monthly_climate[d.month]

        # Multi-day weather wave + daily noise
        wave = 2.6 * math.sin(2.0 * math.pi * i / 11.0) + rng.normal(0, 1.4)
        is_rain = rng.random() < rain_prob
        tmax = round(tmax_m + wave - (3.2 if is_rain else 0.0), 1)
        tmin = round(min(tmax - 4.0, tmin_m + 0.55 * wave + rng.normal(0, 0.9)), 1)
        hum = round(float(np.clip(hum_m + (16.0 if is_rain else 0.0) - 1.3 * wave + rng.normal(0, 5.0), 18.0, 95.0)), 1)
        precip = round(float(rng.uniform(2.5, 28.0) if is_rain else 0.0), 1)

        if tmax >= 40.0 and not is_rain:
            weather_type = "Heatwave"
        elif is_rain:
            weather_type = "Thunderstorm" if precip > 15.0 else "Rain"
        elif d.month in (12, 1) and hum > 72.0:
            weather_type = "Fog / Smog"
        else:
            weather_type = "Clear" if rng.random() > 0.3 else "Partly Cloudy"

        heat_idx = compute_heat_index_c(tmax, hum)
        mean_temp = (tmax + tmin) / 2.0
        cdd = max(0.0, mean_temp - 24.0)
        hdd = max(0.0, 15.0 - mean_temp)
        is_weekend = 1.0 if d.weekday() >= 5 else 0.0

        # Realistic kWh formula with inertia from yesterday + weather physics
        cooling_load = 0.42 * cdd + (0.14 * max(0.0, heat_idx - 34.0))
        heating_load = 0.24 * hdd
        rain_relief = -0.45 if (is_rain and d.month in (5, 6, 7, 8, 9)) else 0.0
        weekend_bump = 0.95 * is_weekend

        # Rare anomaly spike (~2% of days: guests, heavy laundry/ironing, AC left on)
        anomaly_spike = float(rng.uniform(3.0, 5.5)) if rng.random() < 0.02 else 0.0

        target_units = (
            base_load_kwh
            + cooling_load
            + heating_load
            + rain_relief
            + weekend_bump
            + anomaly_spike
            + rng.normal(0, 0.42)
        )
        # Smooth day-to-day household habit inertia
        units = max(1.8, 0.28 * prev_units + 0.72 * target_units)
        prev_units = units

        rows.append(
            {
                "usage_date": d.isoformat(),
                "units_kwh": round(float(units), 2),
                "temp_max_c": tmax,
                "temp_min_c": tmin,
                "humidity_pct": hum,
                "weather_type": weather_type,
                "precipitation_mm": precip,
                "source": "synthetic_bootstrap",
            }
        )

    return pd.DataFrame(rows)
