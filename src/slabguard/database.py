"""Dual-engine database layer for ElectroGuard: Production PostgreSQL (DATABASE_URL) with automatic SQLite fallback."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pandas as pd

from slabguard.config import DB_PATH, DEFAULT_CITY, DEFAULT_TARGET_SLAB, ensure_directories


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt, expected = stored_hash.split("$", 1)
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return hmac.compare_digest(actual, expected)


def _hash_code(code: str) -> str:
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


class SlabGuardDB:
    """Production PostgreSQL (via DATABASE_URL) + local SQLite store for ElectroGuard."""

    def __init__(self, db_path: Path | str | None = None, database_url: Optional[str] = None) -> None:
        ensure_directories()
        if db_path is not None:
            self.database_url = ""
            self.db_path = Path(db_path)
        else:
            env_url = (database_url if database_url is not None else os.getenv("DATABASE_URL", "")).strip()
            if env_url.startswith("postgres://"):
                env_url = "postgresql://" + env_url[len("postgres://"):]
            self.database_url = env_url
            self.db_path = Path(os.getenv("SLABGUARD_DB_PATH", str(DB_PATH)))

        self.is_postgres = self.database_url.startswith("postgresql://")
        self.backend = "postgresql" if self.is_postgres else "sqlite"

        if not self.is_postgres:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self.is_postgres:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.database_url, row_factory=dict_row)
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _sql(self, query: str) -> str:
        return query.replace("?", "%s") if self.is_postgres else query

    def _execute(self, conn: Any, query: str, params: Sequence[Any] = ()) -> Any:
        return conn.execute(self._sql(query), tuple(params))

    def _init_schema(self) -> None:
        if self.is_postgres:
            statements = [
                """
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    auth_provider TEXT NOT NULL DEFAULT 'email',
                    device_token TEXT NOT NULL UNIQUE,
                    city TEXT NOT NULL DEFAULT 'Islamabad',
                    billing_start_day INTEGER NOT NULL DEFAULT 1,
                    target_slab_units INTEGER NOT NULL DEFAULT 200,
                    cycle_start_kwh DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    cycle_start_date TEXT NOT NULL DEFAULT '',
                    is_configured INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """,
                """
                ALTER TABLE users ADD COLUMN IF NOT EXISTS auth_provider TEXT NOT NULL DEFAULT 'email'
                """,
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS password_resets (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    email TEXT NOT NULL,
                    code_hash TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS household_profile (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    city TEXT NOT NULL DEFAULT 'Islamabad',
                    billing_start_day INTEGER NOT NULL DEFAULT 1,
                    target_slab_units INTEGER NOT NULL DEFAULT 200,
                    meter_imp_per_kwh INTEGER NOT NULL DEFAULT 3200,
                    cycle_start_kwh DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    cycle_start_date TEXT NOT NULL DEFAULT '',
                    is_configured INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS meter_readings (
                    id SERIAL PRIMARY KEY,
                    user_id INTEGER NOT NULL DEFAULT 0,
                    recorded_at TEXT NOT NULL,
                    reading_date TEXT NOT NULL,
                    cumulative_kwh DOUBLE PRECISION NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual',
                    notes TEXT DEFAULT ''
                )
                """,
                """
                CREATE TABLE IF NOT EXISTS daily_usage (
                    usage_date TEXT PRIMARY KEY,
                    units_kwh DOUBLE PRECISION NOT NULL,
                    temp_max_c DOUBLE PRECISION NOT NULL,
                    temp_min_c DOUBLE PRECISION NOT NULL,
                    humidity_pct DOUBLE PRECISION NOT NULL,
                    weather_type TEXT NOT NULL DEFAULT 'Clear',
                    precipitation_mm DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL DEFAULT 'meter'
                )
                """,
            ]
            with self._connect() as conn:
                for stmt in statements:
                    conn.execute(stmt)
                row = conn.execute("SELECT COUNT(*) AS c FROM household_profile").fetchone()
                if row["c"] == 0:
                    self._execute(
                        conn,
                        """
                        INSERT INTO household_profile
                        (id, city, billing_start_day, target_slab_units, meter_imp_per_kwh,
                         cycle_start_kwh, cycle_start_date, is_configured, updated_at)
                        VALUES (1, ?, 1, ?, 3200, 0.0, '', 0, ?)
                        """,
                        (DEFAULT_CITY, DEFAULT_TARGET_SLAB, datetime.now().isoformat(timespec="seconds")),
                    )
            return

        # SQLite initialization & safe migrations
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    auth_provider TEXT NOT NULL DEFAULT 'email',
                    device_token TEXT NOT NULL UNIQUE,
                    city TEXT NOT NULL DEFAULT 'Islamabad',
                    billing_start_day INTEGER NOT NULL DEFAULT 1,
                    target_slab_units INTEGER NOT NULL DEFAULT 200,
                    cycle_start_kwh REAL NOT NULL DEFAULT 0.0,
                    cycle_start_date TEXT NOT NULL DEFAULT '',
                    is_configured INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS password_resets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    email TEXT NOT NULL,
                    code_hash TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS household_profile (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    city TEXT NOT NULL DEFAULT 'Islamabad',
                    billing_start_day INTEGER NOT NULL DEFAULT 1,
                    target_slab_units INTEGER NOT NULL DEFAULT 200,
                    meter_imp_per_kwh INTEGER NOT NULL DEFAULT 3200,
                    cycle_start_kwh REAL NOT NULL DEFAULT 0.0,
                    cycle_start_date TEXT NOT NULL DEFAULT '',
                    is_configured INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meter_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL DEFAULT 0,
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
            u_cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
            if "auth_provider" not in u_cols:
                conn.execute("ALTER TABLE users ADD COLUMN auth_provider TEXT NOT NULL DEFAULT 'email'")
            mr_cols = {row["name"] for row in conn.execute("PRAGMA table_info(meter_readings)").fetchall()}
            if "user_id" not in mr_cols:
                conn.execute("ALTER TABLE meter_readings ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
            hp_cols = {row["name"] for row in conn.execute("PRAGMA table_info(household_profile)").fetchall()}
            if "cycle_start_date" not in hp_cols:
                conn.execute("ALTER TABLE household_profile ADD COLUMN cycle_start_date TEXT NOT NULL DEFAULT ''")
            if "is_configured" not in hp_cols:
                conn.execute("ALTER TABLE household_profile ADD COLUMN is_configured INTEGER NOT NULL DEFAULT 0")

            cur = conn.execute("SELECT COUNT(*) AS c FROM household_profile")
            if cur.fetchone()["c"] == 0:
                conn.execute(
                    """
                    INSERT INTO household_profile
                    (id, city, billing_start_day, target_slab_units, meter_imp_per_kwh,
                     cycle_start_kwh, cycle_start_date, is_configured, updated_at)
                    VALUES (1, ?, 1, ?, 3200, 0.0, '', 0, ?)
                    """,
                    (DEFAULT_CITY, DEFAULT_TARGET_SLAB, datetime.now().isoformat(timespec="seconds")),
                )

    # ── Multi-User Accounts, Google Sign-In & Password Recovery ───────────────

    def create_user(self, name: str, email: str, password: str, auth_provider: str = "email") -> Dict[str, Any]:
        clean_email = email.strip().lower()
        clean_name = name.strip()
        now = datetime.now().isoformat(timespec="seconds")
        device_token = f"eg_{secrets.token_hex(12)}"
        pw_hash = hash_password(password)
        with self._connect() as conn:
            existing = self._execute(conn, "SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
            if existing is not None:
                raise ValueError("An account with this email already exists.")
            if self.is_postgres:
                row = self._execute(
                    conn,
                    """
                    INSERT INTO users
                    (name, email, password_hash, auth_provider, device_token, city, billing_start_day,
                     target_slab_units, cycle_start_kwh, cycle_start_date, is_configured, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?, 0.0, '', 0, ?, ?)
                    RETURNING id
                    """,
                    (clean_name, clean_email, pw_hash, auth_provider, device_token, DEFAULT_CITY, DEFAULT_TARGET_SLAB, now, now),
                ).fetchone()
                user_id = int(row["id"])
            else:
                cur = self._execute(
                    conn,
                    """
                    INSERT INTO users
                    (name, email, password_hash, auth_provider, device_token, city, billing_start_day,
                     target_slab_units, cycle_start_kwh, cycle_start_date, is_configured, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?, 0.0, '', 0, ?, ?)
                    """,
                    (clean_name, clean_email, pw_hash, auth_provider, device_token, DEFAULT_CITY, DEFAULT_TARGET_SLAB, now, now),
                )
                user_id = int(cur.lastrowid)
        return self.get_user_by_id(user_id)  # type: ignore[return-value]

    def find_or_create_google_user(self, name: str, email: str) -> Dict[str, Any]:
        clean_email = email.strip().lower()
        with self._connect() as conn:
            row = self._execute(conn, "SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
            if row is not None:
                return self._sanitize_user(dict(row))
        # New Google user: generate a high-entropy placeholder password
        return self.create_user(
            name=name.strip() or clean_email.split("@")[0],
            email=clean_email,
            password=secrets.token_urlsafe(24),
            auth_provider="google",
        )

    def authenticate_user(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        clean_email = email.strip().lower()
        with self._connect() as conn:
            row = self._execute(conn, "SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
            if row is None or not verify_password(password, row["password_hash"]):
                return None
            return self._sanitize_user(dict(row))

    def create_password_reset_code(self, email: str, ttl_minutes: int = 15) -> Optional[str]:
        """Generate a 6-digit reset code for an existing user and store its SHA-256 hash."""
        clean_email = email.strip().lower()
        with self._connect() as conn:
            user = self._execute(conn, "SELECT id FROM users WHERE email = ?", (clean_email,)).fetchone()
            if user is None:
                return None
            code = f"{secrets.randbelow(900000) + 100000}"
            now = datetime.now()
            expires = (now + timedelta(minutes=ttl_minutes)).isoformat(timespec="seconds")
            # Mark prior unused codes for this user as used
            self._execute(conn, "UPDATE password_resets SET used = 1 WHERE user_id = ? AND used = 0", (int(user["id"]),))
            self._execute(
                conn,
                """
                INSERT INTO password_resets (user_id, email, code_hash, expires_at, used, created_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (int(user["id"]), clean_email, _hash_code(code), expires, now.isoformat(timespec="seconds")),
            )
            return code

    def verify_and_reset_password(self, email: str, code: str, new_password: str) -> Optional[Dict[str, Any]]:
        clean_email = email.strip().lower()
        code_h = _hash_code(code)
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            row = self._execute(
                conn,
                """
                SELECT * FROM password_resets
                WHERE email = ? AND used = 0
                ORDER BY id DESC LIMIT 1
                """,
                (clean_email,),
            ).fetchone()
            if row is None:
                return None
            if row["expires_at"] < now_iso:
                return None
            if not hmac.compare_digest(str(row["code_hash"]), code_h):
                return None

            user_id = int(row["user_id"])
            new_hash = hash_password(new_password)
            self._execute(conn, "UPDATE password_resets SET used = 1 WHERE id = ?", (int(row["id"]),))
            self._execute(
                conn,
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (new_hash, now_iso, user_id),
            )
            # Clear old sessions on password reset for security
            self._execute(conn, "DELETE FROM sessions WHERE user_id = ?", (user_id,))
        return self.get_user_by_id(user_id)

    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = self._execute(conn, "SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            return self._sanitize_user(dict(row)) if row else None

    def get_user_by_device_token(self, device_token: str) -> Optional[Dict[str, Any]]:
        if not device_token:
            return None
        with self._connect() as conn:
            row = self._execute(conn, "SELECT * FROM users WHERE device_token = ?", (device_token.strip(),)).fetchone()
            return self._sanitize_user(dict(row)) if row else None

    def create_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            self._execute(
                conn,
                "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, int(user_id), now),
            )
        return token

    def get_user_by_session(self, token: str) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        with self._connect() as conn:
            row = self._execute(
                conn,
                """
                SELECT u.* FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token.strip(),),
            ).fetchone()
            return self._sanitize_user(dict(row)) if row else None

    def delete_session(self, token: str) -> None:
        if not token:
            return
        with self._connect() as conn:
            self._execute(conn, "DELETE FROM sessions WHERE token = ?", (token.strip(),))

    @staticmethod
    def _sanitize_user(row: Dict[str, Any]) -> Dict[str, Any]:
        row.pop("password_hash", None)
        return row

    def update_user_profile(
        self,
        user_id: int,
        city: Optional[str] = None,
        billing_start_day: Optional[int] = None,
        target_slab_units: Optional[int] = None,
        cycle_start_kwh: Optional[float] = None,
        cycle_start_date: Optional[str] = None,
        is_configured: Optional[bool] = None,
    ) -> Dict[str, Any]:
        current = self.get_user_by_id(user_id)
        if not current:
            raise ValueError("User not found.")

        resolved_date = cycle_start_date if cycle_start_date is not None else current.get("cycle_start_date", "")
        resolved_day = int(billing_start_day) if billing_start_day is not None else int(current["billing_start_day"])
        if cycle_start_date:
            try:
                parsed = date.fromisoformat(cycle_start_date[:10])
                resolved_date = parsed.isoformat()
                if billing_start_day is None:
                    resolved_day = min(parsed.day, 28)
            except ValueError:
                pass

        with self._connect() as conn:
            self._execute(
                conn,
                """
                UPDATE users
                SET city = ?, billing_start_day = ?, target_slab_units = ?,
                    cycle_start_kwh = ?, cycle_start_date = ?, is_configured = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    city if city is not None else current["city"],
                    resolved_day,
                    int(target_slab_units) if target_slab_units is not None else current["target_slab_units"],
                    float(cycle_start_kwh) if cycle_start_kwh is not None else current["cycle_start_kwh"],
                    resolved_date,
                    int(bool(is_configured)) if is_configured is not None else int(current.get("is_configured", 0)),
                    datetime.now().isoformat(timespec="seconds"),
                    int(user_id),
                ),
            )
        return self.get_user_by_id(user_id)  # type: ignore[return-value]

    def reset_user_cycle(self, user_id: int) -> Dict[str, Any]:
        with self._connect() as conn:
            self._execute(conn, "DELETE FROM meter_readings WHERE user_id = ?", (int(user_id),))
            self._execute(
                conn,
                """
                UPDATE users
                SET cycle_start_kwh = 0.0, cycle_start_date = '', is_configured = 0, updated_at = ?
                WHERE id = ?
                """,
                (datetime.now().isoformat(timespec="seconds"), int(user_id)),
            )
        return self.get_user_by_id(user_id)  # type: ignore[return-value]

    # ── Legacy Single-Profile Helpers (kept for tests/scripts) ────────────────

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
        cycle_start_date: Optional[str] = None,
        is_configured: Optional[bool] = None,
    ) -> Dict[str, Any]:
        current = self.get_profile()
        resolved_date = cycle_start_date if cycle_start_date is not None else current.get("cycle_start_date", "")
        resolved_day = int(billing_start_day) if billing_start_day is not None else int(current["billing_start_day"])
        with self._connect() as conn:
            self._execute(
                conn,
                """
                UPDATE household_profile
                SET city = ?, billing_start_day = ?, target_slab_units = ?,
                    meter_imp_per_kwh = ?, cycle_start_kwh = ?, cycle_start_date = ?,
                    is_configured = ?, updated_at = ?
                WHERE id = 1
                """,
                (
                    city if city is not None else current["city"],
                    resolved_day,
                    int(target_slab_units) if target_slab_units is not None else current["target_slab_units"],
                    int(meter_imp_per_kwh) if meter_imp_per_kwh is not None else current["meter_imp_per_kwh"],
                    float(cycle_start_kwh) if cycle_start_kwh is not None else current["cycle_start_kwh"],
                    resolved_date,
                    int(bool(is_configured)) if is_configured is not None else int(current.get("is_configured", 0)),
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
        return self.get_profile()

    # ── Meter Readings (Per-User Scoped) ──────────────────────────────────────

    def clear_meter_readings(self, user_id: int = 0) -> int:
        with self._connect() as conn:
            cur = self._execute(conn, "DELETE FROM meter_readings WHERE user_id = ?", (int(user_id),))
            return int(cur.rowcount)

    def add_meter_reading(
        self,
        cumulative_kwh: float,
        source: str = "manual",
        recorded_at: Optional[str] = None,
        notes: str = "",
        user_id: int = 0,
    ) -> Dict[str, Any]:
        ts = recorded_at or datetime.now().isoformat(timespec="seconds")
        reading_date = ts[:10]
        with self._connect() as conn:
            prev = self._execute(
                conn,
                "SELECT cumulative_kwh, reading_date FROM meter_readings WHERE user_id = ? ORDER BY recorded_at DESC, id DESC LIMIT 1",
                (int(user_id),),
            ).fetchone()
            delta_kwh = None
            if prev is not None and cumulative_kwh >= prev["cumulative_kwh"]:
                delta_kwh = round(float(cumulative_kwh) - float(prev["cumulative_kwh"]), 3)

            if self.is_postgres:
                row = self._execute(
                    conn,
                    """
                    INSERT INTO meter_readings (user_id, recorded_at, reading_date, cumulative_kwh, source, notes)
                    VALUES (?, ?, ?, ?, ?, ?)
                    RETURNING id
                    """,
                    (int(user_id), ts, reading_date, float(cumulative_kwh), source, notes),
                ).fetchone()
                reading_id = int(row["id"])
            else:
                cur = self._execute(
                    conn,
                    """
                    INSERT INTO meter_readings (user_id, recorded_at, reading_date, cumulative_kwh, source, notes)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (int(user_id), ts, reading_date, float(cumulative_kwh), source, notes),
                )
                reading_id = int(cur.lastrowid)
        return {
            "id": reading_id,
            "user_id": int(user_id),
            "recorded_at": ts,
            "reading_date": reading_date,
            "cumulative_kwh": round(float(cumulative_kwh), 3),
            "delta_kwh": delta_kwh,
            "source": source,
        }

    def get_latest_meter_reading(self, since_date: Optional[str] = None, user_id: int = 0) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            if since_date:
                row = self._execute(
                    conn,
                    "SELECT * FROM meter_readings WHERE user_id = ? AND reading_date >= ? ORDER BY recorded_at DESC, id DESC LIMIT 1",
                    (int(user_id), since_date[:10]),
                ).fetchone()
            else:
                row = self._execute(
                    conn,
                    "SELECT * FROM meter_readings WHERE user_id = ? ORDER BY recorded_at DESC, id DESC LIMIT 1",
                    (int(user_id),),
                ).fetchone()
            return dict(row) if row else None

    def delete_meter_reading(self, reading_id: int, user_id: Optional[int] = None) -> bool:
        with self._connect() as conn:
            if user_id is not None:
                cur = self._execute(
                    conn,
                    "DELETE FROM meter_readings WHERE id = ? AND user_id = ?",
                    (int(reading_id), int(user_id)),
                )
            else:
                cur = self._execute(conn, "DELETE FROM meter_readings WHERE id = ?", (int(reading_id),))
            return cur.rowcount > 0

    def list_meter_readings(self, limit: int = 50, since_date: Optional[str] = None, user_id: int = 0) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if since_date:
                rows = self._execute(
                    conn,
                    "SELECT * FROM meter_readings WHERE user_id = ? AND reading_date >= ? ORDER BY recorded_at DESC, id DESC LIMIT ?",
                    (int(user_id), since_date[:10], limit),
                ).fetchall()
            else:
                rows = self._execute(
                    conn,
                    "SELECT * FROM meter_readings WHERE user_id = ? ORDER BY recorded_at DESC, id DESC LIMIT ?",
                    (int(user_id), limit),
                ).fetchall()
            return [dict(r) for r in rows]

    # ── ML Daily Usage Table ──────────────────────────────────────────────────

    def upsert_daily_usage_df(self, df: pd.DataFrame) -> int:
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
        sql = self._sql(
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
            """
        )
        with self._connect() as conn:
            if self.is_postgres:
                with conn.cursor() as cur:
                    cur.executemany(sql, rows)
            else:
                conn.executemany(sql, rows)
        return len(rows)

    def get_daily_usage_df(self, days: Optional[int] = None) -> pd.DataFrame:
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM daily_usage ORDER BY usage_date ASC").fetchall()]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["usage_date"] = pd.to_datetime(df["usage_date"])
        if days is not None and len(df) > days:
            df = df.tail(days).reset_index(drop=True)
        return df

    def get_current_cycle_units(self, billing_start_day: int = 1, today: Optional[date] = None) -> Dict[str, Any]:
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
            row = self._execute(
                conn,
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
