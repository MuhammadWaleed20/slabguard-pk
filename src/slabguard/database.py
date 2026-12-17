"""SQLite database layer for meter readings, daily usage, and household profile."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from slabguard.config import DB_PATH, ensure_directories


class SlabGuardDB:
    """Lightweight, production-safe SQLite store for Slab-Guard PK."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS household_profile (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    city TEXT NOT NULL DEFAULT 'Rawalpindi',
                    billing_start_day INTEGER NOT NULL DEFAULT 1,
                    target_slab_units INTEGER NOT NULL DEFAULT 200,
                    meter_imp_per_kwh INTEGER NOT NULL DEFAULT 3200,
                    cycle_start_kwh REAL NOT NULL DEFAULT 10000.0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meter_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    reading_date TEXT NOT NULL,
                    cumulative_kwh REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual',
                    notes TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    usage_date TEXT PRIMARY KEY,
                    units_kwh REAL NOT NULL,
                    temp_max_c REAL NOT NULL,
                    temp_min_c REAL NOT NULL,
                    humidity_pct REAL NOT NULL,
                    weather_type TEXT NOT NULL DEFAULT 'Clear',
                    precipitation_mm REAL NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL DEFAULT 'meter'
                );
                """
            )
            cur = conn.execute("SELECT COUNT(*) AS c FROM household_profile")
            if cur.fetchone()["c"] == 0:
                conn.execute(
                    """
                    INSERT INTO household_profile
                    (id, city, billing_start_day, target_slab_units, meter_imp_per_kwh, cycle_start_kwh, updated_at)
                    VALUES (1, 'Rawalpindi', 1, 200, 3200, 10000.0, ?)
                    """,
                    (datetime.now().isoformat(timespec="seconds"),),
                )

    def get_profile(self) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM household_profile WHERE id = 1").fetchone()
            return dict(row) if row else {}

    def update_profile(
        self,
        city: Optional[str] = None,
        billing_start_day: Optional[int] = None,
        target_slab_units: Optional[int] = None,
        meter_imp_per_kwh: Optional[int] = None,
        cycle_start_kwh: Optional[float] = None,
    ) -> Dict[str, Any]:
        current = self.get_profile()
        updated = {
            "city": city if city is not None else current["city"],
            "billing_start_day": int(billing_start_day) if billing_start_day is not None else current["billing_start_day"],
            "target_slab_units": int(target_slab_units) if target_slab_units is not None else current["target_slab_units"],
            "meter_imp_per_kwh": int(meter_imp_per_kwh) if meter_imp_per_kwh is not None else current["meter_imp_per_kwh"],
            "cycle_start_kwh": float(cycle_start_kwh) if cycle_start_kwh is not None else current["cycle_start_kwh"],
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE household_profile
                SET city = :city,
                    billing_start_day = :billing_start_day,
                    target_slab_units = :target_slab_units,
                    meter_imp_per_kwh = :meter_imp_per_kwh,
                    cycle_start_kwh = :cycle_start_kwh,
                    updated_at = :updated_at
                WHERE id = 1
                """,
                updated,
            )
        return self.get_profile()

    def add_meter_reading(
        self,
        cumulative_kwh: float,
        source: str = "manual",
        recorded_at: Optional[str] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        ts = recorded_at or datetime.now().isoformat(timespec="seconds")
        reading_date = ts[:10]
        with self._connect() as conn:
            prev = conn.execute(
                "SELECT cumulative_kwh, reading_date FROM meter_readings ORDER BY recorded_at DESC, id DESC LIMIT 1"
            ).fetchone()
            delta_kwh = None
            if prev is not None and cumulative_kwh >= prev["cumulative_kwh"]:
                delta_kwh = round(float(cumulative_kwh) - float(prev["cumulative_kwh"]), 3)

            cur = conn.execute(
                """
                INSERT INTO meter_readings (recorded_at, reading_date, cumulative_kwh, source, notes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, reading_date, float(cumulative_kwh), source, notes),
            )
            reading_id = cur.lastrowid
        return {
            "id": reading_id,
            "recorded_at": ts,
            "reading_date": reading_date,
            "cumulative_kwh": round(float(cumulative_kwh), 3),
            "delta_kwh": delta_kwh,
            "source": source,
        }

    def get_latest_meter_reading(self) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM meter_readings ORDER BY recorded_at DESC, id DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def list_meter_readings(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM meter_readings ORDER BY recorded_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_daily_usage_df(self, df: pd.DataFrame) -> int:
        """Bulk insert or update daily usage + weather records."""
        required = {"usage_date", "units_kwh", "temp_max_c", "temp_min_c", "humidity_pct"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        rows = []
        for rec in df.to_dict(orient="records"):
            d_str = str(rec["usage_date"])[:10]
            rows.append(
                (
                    d_str,
                    round(float(rec["units_kwh"]), 3),
                    round(float(rec["temp_max_c"]), 2),
                    round(float(rec["temp_min_c"]), 2),
                    round(float(rec["humidity_pct"]), 2),
                    str(rec.get("weather_type", "Clear")),
                    round(float(rec.get("precipitation_mm", 0.0)), 2),
                    str(rec.get("source", "meter")),
                )
            )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO daily_usage
                (usage_date, units_kwh, temp_max_c, temp_min_c, humidity_pct, weather_type, precipitation_mm, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(usage_date) DO UPDATE SET
                    units_kwh = excluded.units_kwh,
                    temp_max_c = excluded.temp_max_c,
                    temp_min_c = excluded.temp_min_c,
                    humidity_pct = excluded.humidity_pct,
                    weather_type = excluded.weather_type,
                    precipitation_mm = excluded.precipitation_mm,
                    source = excluded.source
                """,
                rows,
            )
        return len(rows)

    def get_daily_usage_df(self, days: Optional[int] = None) -> pd.DataFrame:
        query = "SELECT * FROM daily_usage ORDER BY usage_date ASC"
        with self._connect() as conn:
            df = pd.read_sql_query(query, conn)
        if df.empty:
            return df
        df["usage_date"] = pd.to_datetime(df["usage_date"])
        if days is not None and len(df) > days:
            df = df.tail(days).reset_index(drop=True)
        return df

    def get_current_cycle_units(self, billing_start_day: int = 1, today: Optional[date] = None) -> Dict[str, Any]:
        """Compute units consumed so far in the active billing cycle and days left."""
        today = today or date.today()
        if today.day >= billing_start_day:
            cycle_start = today.replace(day=min(billing_start_day, 28))
            if today.month == 12:
                next_cycle_start = date(today.year + 1, 1, min(billing_start_day, 28))
            else:
                next_cycle_start = date(today.year, today.month + 1, min(billing_start_day, 28))
        else:
            if today.month == 1:
                cycle_start = date(today.year - 1, 12, min(billing_start_day, 28))
            else:
                cycle_start = date(today.year, today.month - 1, min(billing_start_day, 28))
            next_cycle_start = today.replace(day=min(billing_start_day, 28))

        total_cycle_days = (next_cycle_start - cycle_start).days
        days_elapsed = max(1, (today - cycle_start).days + 1)
        days_left = max(0, (next_cycle_start - today).days - 1)

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(units_kwh), 0.0) AS total_units, COUNT(*) AS logged_days
                FROM daily_usage
                WHERE usage_date >= ? AND usage_date <= ?
                """,
                (cycle_start.isoformat(), today.isoformat()),
            ).fetchone()

        return {
            "cycle_start": cycle_start.isoformat(),
            "cycle_end": next_cycle_start.isoformat(),
            "total_cycle_days": total_cycle_days,
            "days_elapsed": days_elapsed,
            "days_left": days_left,
            "units_used": round(float(row["total_units"]), 2),
            "logged_days": int(row["logged_days"]),
        }
