"""Application configuration, file paths, and Pakistani city coordinates."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"

DB_PATH = Path(os.getenv("SLABGUARD_DB_PATH", str(DATA_DIR / "slabguard.db")))
TARIFF_PATH = Path(os.getenv("SLABGUARD_TARIFF_PATH", str(CONFIG_DIR / "tariffs_pk.json")))
MODEL_BUNDLE_PATH = Path(os.getenv("SLABGUARD_MODEL_PATH", str(MODELS_DIR / "forecaster_bundle.pkl")))
ANOMALY_MODEL_PATH = Path(os.getenv("SLABGUARD_ANOMALY_PATH", str(MODELS_DIR / "anomaly_detector.pkl")))

API_SECRET_TOKEN = os.getenv("SLABGUARD_API_TOKEN", "slabguard-dev-token")

# Major Pakistani cities (latitude, longitude) for Open-Meteo Weather API
PAKISTAN_CITIES: Dict[str, Tuple[float, float]] = {
    "Rawalpindi": (33.5651, 73.0169),
    "Islamabad": (33.6844, 73.0479),
    "Gujar Khan": (33.2541, 73.3043),
    "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011),
    "Faisalabad": (31.4504, 73.1350),
    "Multan": (30.1575, 71.5249),
    "Peshawar": (34.0151, 71.5249),
    "Quetta": (30.1798, 66.9750),
    "Sialkot": (32.4945, 74.5229),
    "Gujranwala": (32.1877, 74.1945),
    "Hyderabad": (25.3960, 68.3578),
}

# Typical Pakistani household appliance power draw (kWh per hour of operation)
APPLIANCE_KWH_PER_HOUR: Dict[str, Dict[str, float | str]] = {
    "1.5-Ton Inverter AC (26°C)": {"kwh_per_hr": 1.15, "category": "cooling", "tip": "Raise from 24°C to 26°C or cut 1–2 hrs/day"},
    "1.5-Ton Non-Inverter AC": {"kwh_per_hr": 1.85, "category": "cooling", "tip": "Switch to fan + air cooler during non-peak hours"},
    "Air Cooler (Desert/Room)": {"kwh_per_hr": 0.25, "category": "cooling", "tip": "Uses ~5x less power than an AC"},
    "Electric Iron": {"kwh_per_hr": 1.00, "category": "heavy", "tip": "Batch ironing once a week instead of daily"},
    "Water Pump / Motor (1 HP)": {"kwh_per_hr": 0.75, "category": "heavy", "tip": "Avoid tank overflow; run only when needed"},
    "Electric Geyser / Heater": {"kwh_per_hr": 2.00, "category": "heating", "tip": "Turn off 30 mins after heating; use timer"},
    "Washing Machine": {"kwh_per_hr": 0.50, "category": "heavy", "tip": "Run full loads instead of multiple small loads"},
    "Ceiling Fan (AC/DC)": {"kwh_per_hr": 0.06, "category": "light", "tip": "Very low impact—safe to use normally"},
    "Refrigerator (Inverter)": {"kwh_per_hr": 0.12, "category": "always_on", "tip": "Check door rubber seal & keep thermostat at medium"},
}


def ensure_directories() -> None:
    """Ensure required data and models directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
