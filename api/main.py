"""Slab-Guard PK — Clean FastAPI Backend for Daily Meter Photo Tracking, Weather-Aware Forecasting & Hardware Ingestion."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FRONTEND_INDEX = PROJECT_ROOT / "frontend" / "index.html"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from slabguard.advisor import generate_slab_advice
from slabguard.config import API_SECRET_TOKEN, MODEL_BUNDLE_PATH
from slabguard.database import SlabGuardDB
from slabguard.ml.anomaly import EnergyAnomalyDetector
from slabguard.ml.forecaster import ElectricityForecaster
from slabguard.tariff import PakistanTariffEngine
from slabguard.vision.meter_reader import read_meter_media
from slabguard.weather import fetch_weather_forecast

app = FastAPI(
    title="Slab-Guard PK",
    description="Daily electricity meter photo/video tracker & weather-aware protected slab monitor.",
    version="2.2.0",
)


class MeterReadingIn(BaseModel):
    cumulative_kwh: Optional[float] = Field(None, ge=0)
    pulse_count: Optional[int] = Field(None, ge=1)
    imp_per_kwh: int = Field(3200, ge=100)
    source: str = Field("manual")
    notes: str = ""


class ProfileUpdateIn(BaseModel):
    city: Optional[str] = None
    cycle_start_kwh: Optional[float] = Field(None, ge=0)
    cycle_start_date: Optional[str] = None
    billing_start_day: Optional[int] = Field(None, ge=1, le=28)
    target_slab_units: Optional[int] = Field(None, ge=50, le=2000)
    reset_readings: bool = False


def _verify_token(x_api_token: Optional[str]) -> None:
    if API_SECRET_TOKEN and x_api_token != API_SECRET_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Token header")


def _compute_cycle_window(cycle_start_date: str, billing_start_day: int) -> Tuple[int, int, str]:
    """Return (days_elapsed, days_left, display_start_date) for a 30-day billing cycle."""
    today = date.today()
    if cycle_start_date:
        try:
            start_dt = date.fromisoformat(cycle_start_date[:10])
            elapsed = max(1, (today - start_dt).days)
            if elapsed < 30:
                return elapsed, max(1, 30 - elapsed), start_dt.isoformat()
            cycle_pos = elapsed % 30
            days_elapsed = max(1, cycle_pos)
            days_left = max(1, 30 - cycle_pos)
            return days_elapsed, days_left, start_dt.isoformat()
        except ValueError:
            pass

    if today.day >= billing_start_day:
        days_elapsed = max(1, today.day - billing_start_day)
        start_dt = today.replace(day=min(billing_start_day, 28))
    else:
        days_elapsed = max(1, (30 - billing_start_day) + today.day)
        start_dt = today - timedelta(days=days_elapsed)
    days_left = max(1, 30 - days_elapsed)
    return days_elapsed, days_left, start_dt.isoformat()


def _build_weather_and_forecast(
    city: str,
    units_used: float,
    daily_avg: float,
    days_left: int,
    target_slab: int,
    safe_daily_cap: float,
    has_readings: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fetch live weather for the user's city and compute weather-adjusted month-end bill estimate."""
    forecast_days = max(3, min(days_left, 7))
    try:
        wdf = fetch_weather_forecast(city=city, days=forecast_days)
        today_row = wdf.iloc[0]
        avg_max = float(wdf["temp_max_c"].mean())
        min_low = float(wdf["temp_min_c"].min())
        max_high = float(wdf["temp_max_c"].max())
        humidity = int(round(float(today_row["humidity_pct"])))
        condition = str(today_row["weather_type"])
        temp_now = round(float((today_row["temp_max_c"] + today_row["temp_min_c"]) / 2.0), 1)
        weather_info = {
            "city": city,
            "temp_c": temp_now,
            "temp_high_c": round(float(today_row["temp_max_c"]), 1),
            "temp_low_c": round(float(today_row["temp_min_c"]), 1),
            "range_low_c": round(min_low, 0),
            "range_high_c": round(max_high, 0),
            "humidity_pct": humidity,
            "condition": condition,
        }
    except Exception:
        avg_max = 26.0
        condition = "Clear"
        weather_info = {
            "city": city,
            "temp_c": None,
            "temp_high_c": None,
            "temp_low_c": None,
            "range_low_c": None,
            "range_high_c": None,
            "humidity_pct": None,
            "condition": "Unavailable",
        }

    # Weather sensitivity adjustment for cooling/heating load
    if avg_max >= 38.0:
        weather_factor = 1.18
        weather_context = f"Hot weather ({round(avg_max)}°C highs) in {city} can raise AC usage"
    elif avg_max >= 33.0:
        weather_factor = 1.08
        weather_context = f"Warm weather ({round(avg_max)}°C highs) in {city} may slightly lift cooling load"
    elif avg_max <= 15.0:
        weather_factor = 1.05
        weather_context = f"Cold weather ({round(avg_max)}°C highs) in {city} — watch electric heater/geyser hours"
    else:
        weather_factor = 1.0
        weather_context = f"Mild weather ({round(avg_max)}°C highs) in {city} keeps cooling & heating demand low"

    tariff = PakistanTariffEngine()
    cliff_penalty = round(
        tariff.calculate_bill(201).total_bill_pkr - tariff.calculate_bill(200).total_bill_pkr, 0
    )

    if not has_readings or daily_avg <= 0:
        return weather_info, {
            "has_projection": False,
            "projected_units": 0.0,
            "estimated_bill_pkr": None,
            "slab_category": "Protected" if target_slab <= 200 else "Standard",
            "cliff_warning": "",
            "weather_tip": f"{weather_context}. Log your first meter reading to see your month-end bill forecast.",
        }

    projected_units = round(units_used + (daily_avg * weather_factor * days_left), 1)
    est = tariff.calculate_bill(projected_units)

    cliff_warning = ""
    if projected_units > target_slab:
        if target_slab == 200:
            cliff_warning = f"At this pace you may cross 200 units, losing Protected status (+Rs. {int(cliff_penalty):,} jump)."
        else:
            cliff_warning = f"Projected to exceed your {target_slab}-unit limit by {round(projected_units - target_slab, 1)} units."
        tip = f"{weather_context}. Try keeping daily usage under {safe_daily_cap:.1f} kWh/day for the remaining {days_left} days."
    elif projected_units > target_slab * 0.85:
        tip = f"{weather_context}. You're close to your {target_slab}-unit limit — aim for under {safe_daily_cap:.1f} kWh/day."
    else:
        tip = f"{weather_context}. You're comfortably on track to finish around {round(projected_units)} units."

    return weather_info, {
        "has_projection": True,
        "projected_units": projected_units,
        "estimated_bill_pkr": round(est.total_bill_pkr, 0),
        "slab_category": est.category,
        "cliff_warning": cliff_warning,
        "weather_tip": tip,
    }


def _load_or_train_forecaster(db: SlabGuardDB) -> ElectricityForecaster:
    forecaster = ElectricityForecaster()
    if MODEL_BUNDLE_PATH.exists():
        return forecaster.load()
    df = db.get_daily_usage_df()
    if len(df) < 30:
        raise HTTPException(status_code=400, detail="Run `python scripts/bootstrap.py` first.")
    forecaster.fit(df)
    forecaster.save()
    return forecaster


@app.get("/", include_in_schema=False)
def serve_web_ui() -> FileResponse:
    if not FRONTEND_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(FRONTEND_INDEX))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "slabguard-pk",
        "version": "2.2.0",
        "model_ready": MODEL_BUNDLE_PATH.exists(),
    }


@app.get("/api/dashboard")
def get_dashboard() -> Dict[str, Any]:
    """Return user profile, current-cycle readings, live weather, and bill forecast."""
    db = SlabGuardDB()
    profile = db.get_profile()
    is_configured = bool(profile.get("is_configured"))

    city = str(profile.get("city", "Islamabad"))
    cycle_start = float(profile.get("cycle_start_kwh", 0.0))
    cycle_start_date = str(profile.get("cycle_start_date", "") or "")
    target_slab = int(profile.get("target_slab_units", 200))
    billing_day = int(profile.get("billing_start_day", 1))
    days_elapsed, days_left, resolved_start_date = _compute_cycle_window(cycle_start_date, billing_day)

    raw_readings = (
        db.list_meter_readings(limit=60, since_date=cycle_start_date or None)
        if is_configured
        else []
    )
    chronological = list(reversed(raw_readings))

    enriched: List[Dict[str, Any]] = []
    prev_kwh = cycle_start
    for row in chronological:
        curr = float(row["cumulative_kwh"])
        daily_delta = round(max(0.0, curr - prev_kwh), 2) if curr >= prev_kwh else 0.0
        enriched.append({
            "id": row["id"],
            "reading_date": row["reading_date"],
            "recorded_at": row["recorded_at"],
            "cumulative_kwh": round(curr, 2),
            "daily_kwh": daily_delta,
        })
        prev_kwh = curr

    latest_kwh = enriched[-1]["cumulative_kwh"] if enriched else cycle_start
    units_used = round(max(0.0, latest_kwh - cycle_start), 2) if (is_configured and enriched) else 0.0
    today_kwh = enriched[-1]["daily_kwh"] if enriched else 0.0
    daily_avg = round(units_used / days_elapsed, 2) if units_used > 0 else 0.0
    remaining_units = round(max(0.0, target_slab - units_used), 2)
    safe_daily_cap = round(remaining_units / days_left, 2)

    weather_info, bill_forecast = _build_weather_and_forecast(
        city=city,
        units_used=units_used,
        daily_avg=daily_avg,
        days_left=days_left,
        target_slab=target_slab,
        safe_daily_cap=safe_daily_cap,
        has_readings=bool(enriched),
    )

    projected_total = bill_forecast["projected_units"]
    if units_used >= target_slab or (bill_forecast["has_projection"] and projected_total > target_slab):
        status_mode = "DANGER"
    elif bill_forecast["has_projection"] and projected_total > target_slab * 0.85:
        status_mode = "CAUTION"
    else:
        status_mode = "SAFE"

    return {
        "is_configured": is_configured,
        "profile": {
            "city": city,
            "cycle_start_kwh": cycle_start,
            "cycle_start_date": resolved_start_date if cycle_start_date else "",
            "billing_start_day": billing_day,
            "target_slab_units": target_slab,
        },
        "weather": weather_info,
        "forecast": bill_forecast,
        "summary": {
            "cycle_start_kwh": cycle_start,
            "latest_kwh": latest_kwh,
            "units_used": units_used,
            "today_kwh": today_kwh,
            "daily_avg": daily_avg,
            "days_elapsed": days_elapsed,
            "days_left": days_left,
            "remaining_units": remaining_units,
            "safe_daily_cap": safe_daily_cap,
            "projected_total": projected_total,
            "target_slab": target_slab,
            "status_mode": status_mode,
        },
        "readings": list(reversed(enriched)),
    }


@app.post("/api/profile")
def update_profile(payload: ProfileUpdateIn) -> Dict[str, Any]:
    db = SlabGuardDB()
    if payload.reset_readings:
        db.clear_meter_readings()
    configured_flag = True if (payload.cycle_start_kwh is not None) else None
    updated = db.update_profile(
        city=payload.city,
        cycle_start_kwh=payload.cycle_start_kwh,
        cycle_start_date=payload.cycle_start_date,
        billing_start_day=payload.billing_start_day,
        target_slab_units=payload.target_slab_units,
        is_configured=configured_flag,
    )
    return {"status": "updated", "profile": updated}


@app.post("/api/reset")
def reset_user_cycle() -> Dict[str, Any]:
    """Reset readings and cycle settings so a new user or new billing month can start fresh."""
    db = SlabGuardDB()
    profile = db.reset_cycle()
    return {"status": "reset", "profile": profile}


@app.post("/api/reading")
def ingest_meter_reading(payload: MeterReadingIn, x_api_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """Ingest meter readings from ESP32/NodeMCU PZEM hardware or manual confirmation."""
    if payload.source not in ("manual", "manual_ui", "confirmed_photo"):
        _verify_token(x_api_token)
    db = SlabGuardDB()

    if payload.cumulative_kwh is not None:
        new_kwh = float(payload.cumulative_kwh)
    elif payload.pulse_count is not None:
        profile = db.get_profile()
        latest = db.get_latest_meter_reading(since_date=profile.get("cycle_start_date") or None)
        base_kwh = float(latest["cumulative_kwh"]) if latest else float(profile["cycle_start_kwh"])
        new_kwh = base_kwh + (payload.pulse_count / float(payload.imp_per_kwh))
    else:
        raise HTTPException(status_code=422, detail="Provide either `cumulative_kwh` or `pulse_count`.")

    saved = db.add_meter_reading(cumulative_kwh=new_kwh, source=payload.source, notes=payload.notes)
    return {"status": "recorded", "reading": saved}


@app.delete("/api/reading/{reading_id}")
def remove_meter_reading(reading_id: int) -> Dict[str, Any]:
    db = SlabGuardDB()
    deleted = db.delete_meter_reading(reading_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Reading not found.")
    return {"status": "deleted", "id": reading_id}


@app.post("/api/reading/photo")
@app.post("/api/reading/media")
async def ingest_meter_photo(
    file: UploadFile = File(...),
    auto_save: bool = True,
    rotate_deg: int = 0,
    x_gemini_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Upload a meter photo or 30s video: enhances brightness/glare, reads kWh, and logs daily usage."""
    db = SlabGuardDB()
    profile = db.get_profile()
    start_kwh = float(profile.get("cycle_start_kwh", 0.0))
    cycle_start_date = str(profile.get("cycle_start_date", "") or "")

    latest = db.get_latest_meter_reading(since_date=cycle_start_date or None)
    prev_kwh = float(latest["cumulative_kwh"]) if latest else start_kwh

    suffix = Path(file.filename or "meter.jpg").suffix or ".jpg"
    content = await file.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = read_meter_media(tmp_path, last_known_kwh=prev_kwh, api_key=x_gemini_key, rotate_deg=rotate_deg)
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    saved = None
    daily_delta = None
    needs_confirmation = False
    warning_note = ""

    if result.detected_kwh is not None:
        detected_val = float(result.detected_kwh)
        raw_delta = round(detected_val - prev_kwh, 2)
        daily_delta = round(max(0.0, raw_delta), 2)
        if prev_kwh > 0 and (raw_delta < -0.5 or raw_delta > 150.0):
            needs_confirmation = True
            warning_note = (
                f"Detected {detected_val:g} kWh, which is a {raw_delta:+.1f} kWh jump from your "
                f"previous reading ({prev_kwh:g} kWh). Check the enhanced photo, rotate if sideways, "
                "or click Save Anyway."
            )
        elif auto_save:
            saved = db.add_meter_reading(
                cumulative_kwh=detected_val,
                source="photo",
                notes="Auto-read from meter photo",
            )

    return {
        "detected_kwh": result.detected_kwh,
        "daily_delta_kwh": daily_delta,
        "cycle_units_used": round(max(0.0, float(result.detected_kwh) - start_kwh), 2) if result.detected_kwh is not None else None,
        "needs_confirmation": needs_confirmation,
        "warning_note": warning_note,
        "validation_note": result.validation_note,
        "enhanced_image_b64": result.enhanced_image_b64,
        "saved_reading": saved,
    }


@app.get("/api/advice")
def get_live_advice(city: Optional[str] = None, target_slab: Optional[int] = None) -> Dict[str, Any]:
    db = SlabGuardDB()
    profile = db.get_profile()
    use_city = city or profile["city"]
    use_slab = int(target_slab or profile["target_slab_units"])

    cycle = db.get_current_cycle_units(billing_start_day=int(profile["billing_start_day"]))
    days_left = max(1, int(cycle["days_left"]))

    history_df = db.get_daily_usage_df()
    forecaster = _load_or_train_forecaster(db)
    weather_df = fetch_weather_forecast(city=use_city, days=days_left)
    forecast_df = forecaster.forecast_days(history_df, weather_df)

    tariff = PakistanTariffEngine()
    advice = generate_slab_advice(
        units_used_so_far=cycle["units_used"],
        days_left=cycle["days_left"],
        forecast_df=forecast_df,
        tariff_engine=tariff,
        target_slab=use_slab,
    )
    return {
        "city": use_city,
        "cycle": cycle,
        "advice": advice,
        "daily_forecast": forecast_df.to_dict(orient="records"),
    }


@app.post("/api/retrain")
def retrain_models(x_api_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _verify_token(x_api_token)
    db = SlabGuardDB()
    df = db.get_daily_usage_df()
    if len(df) < 30:
        raise HTTPException(status_code=400, detail="Need at least 30 daily records to retrain.")
    forecaster = ElectricityForecaster()
    metrics = forecaster.fit(df)
    forecaster.save()
    EnergyAnomalyDetector().fit(df).save()
    return {"status": "retrained", "metrics": metrics.__dict__}
