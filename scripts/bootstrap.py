"""One-command setup script: initializes SQLite DB, loads starter data, and trains Pure ML models."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from slabguard.database import SlabGuardDB
from slabguard.ml.anomaly import EnergyAnomalyDetector
from slabguard.ml.data_generator import generate_pakistani_household_dataset
from slabguard.ml.forecaster import ElectricityForecaster


def main() -> None:
    print("1/3 Initializing SQLite database...")
    db = SlabGuardDB()

    existing = db.get_daily_usage_df()
    if len(existing) < 60:
        print("2/3 Generating 2 years of realistic Pakistani household energy + weather history...")
        df = generate_pakistani_household_dataset(days=730)
        count = db.upsert_daily_usage_df(df)
        print(f"    Inserted {count} daily records into {db.db_path}")
    else:
        df = existing
        print(f"2/3 Found {len(df)} existing daily records in database.")

    print("3/3 Training Pure ML quantile forecaster & Isolation Forest anomaly detector...")
    forecaster = ElectricityForecaster()
    metrics = forecaster.fit(df)
    forecaster.save()

    anomaly = EnergyAnomalyDetector()
    anomaly.fit(df).save()

    print("\n--- Training Complete ---")
    print(f"ML Engine : {metrics.engine}")
    print(f"Train/Test: {metrics.train_rows} / {metrics.test_rows} days (strict chronological split)")
    print(f"MAE       : {metrics.mae_kwh:.3f} kWh/day")
    print(f"RMSE      : {metrics.rmse_kwh:.3f} kWh/day")
    print(f"R² Score  : {metrics.r2_score:.3f}")
    print(f"MAPE      : {metrics.mape_pct:.2f}%")
    print("Top Features:", ", ".join(f"{f['feature']} ({f['importance']:.2f})" for f in metrics.top_features[:5]))
    print("\nNext steps:")
    print("  Launch Dashboard : streamlit run app.py")
    print("  Launch API Server: uvicorn api.main:app --reload")


if __name__ == "__main__":
    main()
