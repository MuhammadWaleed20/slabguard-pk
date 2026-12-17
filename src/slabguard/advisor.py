"""Real-life Slab-Guard decision engine: Green/Yellow/Red mode, daily cap, appliance plan & PKR savings."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import pandas as pd

from slabguard.config import APPLIANCE_KWH_PER_HOUR
from slabguard.tariff import PakistanTariffEngine


def _estimate_crossing_probability(p10: float, p50: float, p90: float, threshold: float) -> float:
    """Estimate probability of exceeding threshold from P10/P50/P90 quantile totals."""
    if p90 <= p10 + 1e-6:
        return 100.0 if p50 > threshold else 0.0
    # Approximate Gaussian std from 10th-90th percentile span (2 * 1.2816 * sigma)
    sigma = max(1.0, (p90 - p10) / 2.563)
    z = (threshold - p50) / sigma
    # P(Total > threshold) = 1 - Phi(z)
    prob = 0.5 * math.erfc(z / math.sqrt(2.0))
    return round(float(max(0.0, min(100.0, prob * 100.0))), 1)


def _build_appliance_actions(daily_cut_kwh: float, upcoming_weather_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Translate a required daily unit cutback into concrete Pakistani household appliance actions."""
    if daily_cut_kwh <= 0.2:
        return [
            {
                "action": "Normal operation—no cutbacks needed",
                "estimated_saving_kwh": 0.0,
                "reason": "Projected usage stays comfortably inside your safe slab.",
            }
        ]

    avg_tmax = float(upcoming_weather_df["temp_max_c"].mean()) if not upcoming_weather_df.empty else 30.0
    is_hot = avg_tmax >= 32.0
    is_cold = avg_tmax <= 18.0

    actions: List[Dict[str, Any]] = []
    remaining_cut = daily_cut_kwh

    if is_hot:
        ac_cut = min(remaining_cut, 2.3)
        hrs = max(1.0, round(ac_cut / float(APPLIANCE_KWH_PER_HOUR["1.5-Ton Inverter AC (26°C)"]["kwh_per_hr"]), 1))
        actions.append(
            {
                "action": f"Reduce AC runtime by ~{hrs} hr/day (or keep thermostat at 26–27°C with fan on)",
                "estimated_saving_kwh": round(ac_cut, 2),
                "reason": f"Hot weather ahead (avg high {avg_tmax:.1f}°C) drives cooling load.",
            }
        )
        remaining_cut -= ac_cut

    if is_cold and remaining_cut > 0.2:
        geyser_cut = min(remaining_cut, 2.0)
        actions.append(
            {
                "action": "Limit electric geyser/heater by 1 hr/day (turn off immediately after heating)",
                "estimated_saving_kwh": round(geyser_cut, 2),
                "reason": f"Cool weather ahead (avg high {avg_tmax:.1f}°C) spikes heating load.",
            }
        )
        remaining_cut -= geyser_cut

    if remaining_cut > 0.2:
        iron_cut = min(remaining_cut, 1.0)
        actions.append(
            {
                "action": "Batch electric ironing & washing machine into 1–2 days instead of daily",
                "estimated_saving_kwh": round(iron_cut, 2),
                "reason": "Iron + washing machine draw 1.0–1.5 units/hr.",
            }
        )
        remaining_cut -= iron_cut

    if remaining_cut > 0.2:
        pump_cut = min(remaining_cut, 0.75)
        actions.append(
            {
                "action": "Avoid water motor overflow & unplug standby heavy chargers/UPS overcharging",
                "estimated_saving_kwh": round(pump_cut, 2),
                "reason": "1 HP water motor draws ~0.75 units/hr.",
            }
        )

    return actions


def generate_slab_advice(
    units_used_so_far: float,
    days_left: int,
    forecast_df: pd.DataFrame,
    tariff_engine: PakistanTariffEngine,
    target_slab: int = 200,
) -> Dict[str, Any]:
    """Combine current meter units + ML weather forecast + tariff slabs into actionable daily advice."""
    remaining_df = forecast_df.head(max(0, int(days_left))).copy()

    rem_p10 = float(remaining_df["pred_p10_kwh"].sum()) if not remaining_df.empty else 0.0
    rem_p50 = float(remaining_df["pred_p50_kwh"].sum()) if not remaining_df.empty else 0.0
    rem_p90 = float(remaining_df["pred_p90_kwh"].sum()) if not remaining_df.empty else 0.0

    total_p10 = round(units_used_so_far + rem_p10, 1)
    total_p50 = round(units_used_so_far + rem_p50, 1)
    total_p90 = round(units_used_so_far + rem_p90, 1)

    safe_cap_total = float(target_slab) - 2.0  # 2-unit safety buffer (e.g., aim for 198 instead of 200)
    units_remaining_budget = max(0.0, safe_cap_total - units_used_so_far)
    safe_daily_allowance = round(units_remaining_budget / max(1, days_left), 2) if days_left > 0 else 0.0
    expected_daily_burn = round(rem_p50 / max(1, days_left), 2) if days_left > 0 else 0.0
    daily_cut_needed = max(0.0, round(expected_daily_burn - safe_daily_allowance, 2))

    cross_prob = _estimate_crossing_probability(total_p10, total_p50, total_p90, float(target_slab))

    # Determine operational mode
    if units_used_so_far > target_slab:
        mode = "CROSSED"
        headline = f"Already crossed {target_slab} units—focus on staying below the next slab ({target_slab + 100} units)."
        usage_level = "LOW"
    elif total_p50 > target_slab or cross_prob >= 55.0:
        mode = "SLAB_DANGER"
        headline = f"High risk ({cross_prob:.0f}%) of crossing {target_slab} units—switch to LOW electricity usage now."
        usage_level = "LOW"
    elif total_p50 >= target_slab - 15 or cross_prob >= 25.0:
        mode = "CAUTION"
        headline = f"Close to the {target_slab}-unit limit—use MODERATE electricity and watch peak appliances."
        usage_level = "MODERATE"
    else:
        mode = "SAFE"
        headline = f"On track to finish comfortably under {target_slab} units—NORMAL electricity usage is safe."
        usage_level = "NORMAL"

    # Weather summary for remaining cycle
    weather_summary = "Mild"
    if not remaining_df.empty:
        max_t = float(remaining_df["temp_max_c"].max())
        rain_days = int(remaining_df["weather_type"].str.contains("Rain|Storm|Shower", case=False).sum())
        if max_t >= 40.0:
            weather_summary = f"Heatwave alert (up to {max_t:.0f}°C) — expect elevated cooling demand"
        elif max_t >= 34.0:
            weather_summary = f"Hot stretch ahead (up to {max_t:.0f}°C, {rain_days} rain day(s))"
        elif max_t <= 18.0:
            weather_summary = f"Cold stretch ahead (highs around {max_t:.0f}°C) — watch heater/geyser load"
        else:
            weather_summary = f"Moderate weather ahead (max {max_t:.0f}°C, {rain_days} rain day(s))"

    bill_analysis = tariff_engine.cliff_penalty_analysis(total_p50, target_units=safe_cap_total)
    actions = _build_appliance_actions(daily_cut_needed, remaining_df)

    return {
        "mode": mode,
        "recommended_usage_level": usage_level,
        "headline": headline,
        "units_used_so_far": round(units_used_so_far, 2),
        "days_left": int(days_left),
        "target_slab_units": int(target_slab),
        "projected_total_p10": total_p10,
        "projected_total_p50": total_p50,
        "projected_total_p90": total_p90,
        "crossing_probability_pct": cross_prob,
        "expected_daily_burn_kwh": expected_daily_burn,
        "safe_daily_allowance_kwh": safe_daily_allowance,
        "daily_cut_needed_kwh": daily_cut_needed,
        "weather_outlook": weather_summary,
        "bill_analysis": bill_analysis,
        "appliance_actions": actions,
    }
