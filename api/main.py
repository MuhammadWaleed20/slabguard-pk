"""Production FastAPI server serving the Slab-Guard PK Web UI, ESP32/Photo meter ingestion, and ML slab advice."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Optional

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
    title="Slab-Guard PK API",
    description="Production Web UI + automated ESP32/photo meter ingestion + weather-aware Pure ML forecasting API.",
    version="1.2.0",
)


class MeterReadingIn(BaseModel):
    cumulative_kwh: Optional[float] = Field(None, ge=0, description="Exact cumulative kWh displayed on meter")
    pulse_count: Optional[int] = Field(None, ge=1, description="Blinking LED pulse count since last post (ESP32)")
    imp_per_kwh: int = Field(3200, ge=100, description="Meter LED blink rate (usually 3200 or 1600 imp/kWh)")
    source: str = Field("esp32_led", description="Source label: esp32_led, esp32_pzem, phone_photo, or manual")
    notes: str = ""


def _verify_token(x_api_token: Optional[str]) -> None:
    if API_SECRET_TOKEN and x_api_token != API_SECRET_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Token header")


def _load_or_train_forecaster(db: SlabGuardDB) -> ElectricityForecaster:
    forecaster = ElectricityForecaster()
    if MODEL_BUNDLE_PATH.exists():
        return forecaster.load()
    df = db.get_daily_usage_df()
    if len(df) < 30:
        raise HTTPException(status_code=400, detail="Run `python scripts/bootstrap.py` first to initialize training data.")
    forecaster.fit(df)
    forecaster.save()
    return forecaster


@app.get("/", include_in_schema=False)
def serve_web_ui() -> FileResponse:
    """Serve the production Slab-Guard PK Web UI directly from FastAPI."""
    if not FRONTEND_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(FRONTEND_INDEX))


@app.get("/api/health")
def health_check() -> dict:
    return {"status": "ok", "service": "slabguard-pk", "model_ready": MODEL_BUNDLE_PATH.exists()}


@app.post("/api/reading")
def ingest_meter_reading(payload: MeterReadingIn, x_api_token: Optional[str] = Header(default=None)) -> dict:
    """Ingest live meter readings from ESP32 PZEM/LED sensor or manual entry."""
    _verify_token(x_api_token)
    db = SlabGuardDB()

    if payload.cumulative_kwh is not None:
        new_kwh = float(payload.cumulative_kwh)
    elif payload.pulse_count is not None:
        latest = db.get_latest_meter_reading()
        base_kwh = float(latest["cumulative_kwh"]) if latest else float(db.get_profile()["cycle_start_kwh"])
        new_kwh = base_kwh + (payload.pulse_count / float(payload.imp_per_kwh))
    else:
        raise HTTPException(status_code=422, detail="Provide either `cumulative_kwh` or `pulse_count`.")

    saved = db.add_meter_reading(cumulative_kwh=new_kwh, source=payload.source, notes=payload.notes)
    return {"status": "recorded", "reading": saved}


@app.post("/api/reading/photo")
@app.post("/api/reading/media")
async def ingest_meter_photo(
    file: UploadFile = File(...),
    auto_save: bool = False,
    cycle_start_kwh: Optional[float] = None,
) -> dict:
    """Upload a meter LCD photo, 15-30s cycling meter video (.mp4/.mov), or bill photo to extract kWh."""
    db = SlabGuardDB()
    latest = db.get_latest_meter_reading()
    last_kwh = float(cycle_start_kwh) if cycle_start_kwh is not None and cycle_start_kwh > 0 else (
        float(latest["cumulative_kwh"]) if latest else None
    )

    suffix = Path(file.filename or "meter.jpg").suffix or ".jpg"
    content = await file.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = read_meter_media(tmp_path, last_known_kwh=last_kwh)
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    saved = None
    if auto_save and result.detected_kwh is not None:
        saved = db.add_meter_reading(
            cumulative_kwh=result.detected_kwh,
            source=f"photo_{result.method}",
            notes=result.validation_note,
        )

    return {
        "detected_kwh": result.detected_kwh,
        "confidence": result.confidence,
        "method": result.method,
        "candidates": result.candidates,
        "qr_payload": result.qr_payload,
        "validation_note": result.validation_note,
        "saved_reading": saved,
    }


@app.get("/api/advice")
def get_live_advice(city: Optional[str] = None, target_slab: Optional[int] = None) -> dict:
    """Return live weather-adjusted ML forecast, slab-crossing risk, and daily usage advice."""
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
def retrain_models(x_api_token: Optional[str] = Header(default=None)) -> dict:
    """Retrain Pure ML forecaster and anomaly detector on the latest SQLite history."""
    _verify_token(x_api_token)
    db = SlabGuardDB()
    df = db.get_daily_usage_df()
    if len(df) < 30:
        raise HTTPException(status_code=400, detail="Need at least 30 daily records to retrain.")

    forecaster = ElectricityForecaster()
    metrics = forecaster.fit(df)
    forecaster.save()

    anomaly = EnergyAnomalyDetector()
    anomaly.fit(df).save()
    return {"status": "retrained", "metrics": metrics.__dict__}
