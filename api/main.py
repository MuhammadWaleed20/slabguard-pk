"""ElectroGuard — Multi-User FastAPI Backend with Google Sign-In, Password Recovery, PostgreSQL & Hardware Ingestion."""

from __future__ import annotations

from datetime import date
from email.message import EmailMessage
import os
from pathlib import Path
import smtplib
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Cookie, FastAPI, File, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
FRONTEND_INDEX = PROJECT_ROOT / "frontend" / "index.html"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from slabguard.config import MODEL_BUNDLE_PATH
from slabguard.database import SlabGuardDB
from slabguard.vision.meter_reader import read_meter_media

SESSION_COOKIE = "eg_session"

app = FastAPI(
    title="ElectroGuard",
    description="Simple multi-user electricity usage & protected-slab tracker.",
    version="3.3.0",
)


class RegisterIn(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)


class LoginIn(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class GoogleAuthIn(BaseModel):
    credential: str = Field(..., min_length=20)


class ForgotPasswordIn(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)


class ResetPasswordIn(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    code: str = Field(..., min_length=6, max_length=6)
    new_password: str = Field(..., min_length=6, max_length=128)


class ProfileUpdateIn(BaseModel):
    cycle_start_kwh: Optional[float] = Field(None, ge=0)
    cycle_start_date: Optional[str] = None
    target_slab_units: Optional[int] = Field(None, ge=50, le=2000)
    reset_readings: bool = False


class MeterReadingIn(BaseModel):
    cumulative_kwh: Optional[float] = Field(None, ge=0)
    pulse_count: Optional[int] = Field(None, ge=1)
    imp_per_kwh: int = Field(3200, ge=100)
    source: str = Field("manual")
    notes: str = ""


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 30,
    )


def _extract_session_token(
    eg_session: Optional[str],
    authorization: Optional[str],
) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    if eg_session:
        return eg_session.strip()
    return None


def _require_user(
    db: SlabGuardDB,
    eg_session: Optional[str],
    authorization: Optional[str],
) -> Dict[str, Any]:
    token = _extract_session_token(eg_session, authorization)
    user = db.get_user_by_session(token or "")
    if not user:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    return user


def _send_reset_email(to_email: str, code: str) -> bool:
    """Send 6-digit password recovery code via SMTP (e.g. Gmail App Password) if configured."""
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_from = os.getenv("SMTP_FROM", smtp_user).strip()

    if not smtp_user or not smtp_pass:
        return False

    msg = EmailMessage()
    msg["Subject"] = "ElectroGuard — Password Reset Code"
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(
        f"Your ElectroGuard password reset code is: {code}\n\n"
        "This code expires in 15 minutes. If you did not request a password reset, you can ignore this email."
    )
    with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
        server.starttls()
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)
    return True


def _compute_cycle_window(cycle_start_date: str, billing_start_day: int) -> Tuple[int, int]:
    today = date.today()
    if cycle_start_date:
        try:
            start_dt = date.fromisoformat(cycle_start_date[:10])
            elapsed = max(1, (today - start_dt).days)
            if elapsed < 30:
                return elapsed, max(1, 30 - elapsed)
            cycle_pos = elapsed % 30
            return max(1, cycle_pos), max(1, 30 - cycle_pos)
        except ValueError:
            pass
    if today.day >= billing_start_day:
        days_elapsed = max(1, today.day - billing_start_day)
    else:
        days_elapsed = max(1, (30 - billing_start_day) + today.day)
    return days_elapsed, max(1, 30 - days_elapsed)


@app.get("/", include_in_schema=False)
def serve_web_ui() -> FileResponse:
    if not FRONTEND_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(FRONTEND_INDEX))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    db = SlabGuardDB()
    return {
        "status": "ok",
        "service": "electroguard",
        "version": "3.3.0",
        "database": db.backend,
        "google_auth_enabled": bool(os.getenv("GOOGLE_CLIENT_ID", "").strip()),
        "smtp_enabled": bool(os.getenv("SMTP_USER", "").strip() and os.getenv("SMTP_PASS", "").strip()),
        "model_ready": MODEL_BUNDLE_PATH.exists(),
        "yolo_lcd_model_ready": (PROJECT_ROOT / "models" / "yolov8n_lcd_best.onnx").exists(),
    }


@app.get("/api/auth/config")
def get_auth_config() -> Dict[str, Any]:
    return {
        "google_client_id": os.getenv("GOOGLE_CLIENT_ID", "").strip(),
        "smtp_enabled": bool(os.getenv("SMTP_USER", "").strip() and os.getenv("SMTP_PASS", "").strip()),
    }


# ── Authentication Endpoints ──────────────────────────────────────────────────

@app.post("/api/auth/register")
def register_user(payload: RegisterIn, response: Response) -> Dict[str, Any]:
    if "@" not in payload.email or "." not in payload.email:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    db = SlabGuardDB()
    try:
        user = db.create_user(name=payload.name, email=payload.email, password=payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    token = db.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"status": "registered", "token": token, "user": user}


@app.post("/api/auth/login")
def login_user(payload: LoginIn, response: Response) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = db.authenticate_user(email=payload.email, password=payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Incorrect email or password.")

    token = db.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"status": "logged_in", "token": token, "user": user}


@app.post("/api/auth/google")
def google_sign_in(payload: GoogleAuthIn, response: Response) -> Dict[str, Any]:
    """Verify Google Identity Services ID token server-side and log in or register the user."""
    google_client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    if not google_client_id:
        raise HTTPException(status_code=503, detail="Google Sign-In is not configured on this server yet.")

    try:
        resp = requests.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"id_token": payload.credential},
            timeout=10,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=401, detail="Invalid Google sign-in token.")
        info = resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Could not verify Google token.") from exc

    if info.get("aud") != google_client_id:
        raise HTTPException(status_code=401, detail="Google token client ID mismatch.")
    if str(info.get("email_verified", "")).lower() != "true":
        raise HTTPException(status_code=401, detail="Google email is not verified.")

    email = str(info.get("email", "")).strip().lower()
    name = str(info.get("name") or email.split("@")[0]).strip()
    if not email:
        raise HTTPException(status_code=400, detail="Google account did not return an email.")

    db = SlabGuardDB()
    user = db.find_or_create_google_user(name=name, email=email)
    token = db.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"status": "logged_in", "token": token, "user": user}


@app.post("/api/auth/forgot-password")
def forgot_password(payload: ForgotPasswordIn) -> Dict[str, Any]:
    """Generate a 6-digit password reset code (15-min expiry) and email via SMTP if configured."""
    db = SlabGuardDB()
    code = db.create_password_reset_code(payload.email)
    if not code:
        # Generic response to avoid exposing whether an email exists when SMTP is active
        return {
            "status": "sent",
            "message": "If an account exists for that email, a 6-digit reset code has been generated.",
            "email_sent": False,
        }

    email_sent = False
    try:
        email_sent = _send_reset_email(payload.email.strip().lower(), code)
    except Exception:
        email_sent = False

    if email_sent:
        return {
            "status": "sent",
            "message": "We sent a 6-digit reset code to your email. Enter it below within 15 minutes.",
            "email_sent": True,
        }

    # Instant fallback when SMTP_USER/SMTP_PASS are not configured yet so recovery still works
    return {
        "status": "sent",
        "message": "Email sending (SMTP) is not configured yet — use this 15-minute reset code below:",
        "email_sent": False,
        "demo_code": code,
    }


@app.post("/api/auth/reset-password")
def reset_password(payload: ResetPasswordIn, response: Response) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = db.verify_and_reset_password(
        email=payload.email,
        code=payload.code,
        new_password=payload.new_password,
    )
    if not user:
        raise HTTPException(status_code=400, detail="Invalid or expired 6-digit reset code.")

    token = db.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"status": "password_reset", "token": token, "user": user}


@app.post("/api/auth/logout")
def logout_user(
    response: Response,
    eg_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    db = SlabGuardDB()
    token = _extract_session_token(eg_session, authorization)
    if token:
        db.delete_session(token)
    response.delete_cookie(SESSION_COOKIE)
    return {"status": "logged_out"}


@app.get("/api/auth/me")
def get_current_user(
    eg_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = _require_user(db, eg_session, authorization)
    return {"user": user}


# ── Per-User Dashboard & Profile ──────────────────────────────────────────────

@app.get("/api/dashboard")
def get_dashboard(
    eg_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = _require_user(db, eg_session, authorization)
    user_id = int(user["id"])
    is_configured = bool(user.get("is_configured"))

    cycle_start = float(user.get("cycle_start_kwh", 0.0))
    cycle_start_date = str(user.get("cycle_start_date", "") or "")
    target_slab = int(user.get("target_slab_units", 200))
    billing_day = int(user.get("billing_start_day", 1))
    days_elapsed, days_left = _compute_cycle_window(cycle_start_date, billing_day)

    raw_readings = (
        db.list_meter_readings(limit=60, since_date=cycle_start_date or None, user_id=user_id)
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
    daily_avg = round(units_used / days_elapsed, 2) if units_used > 0 else 0.0
    remaining_units = round(max(0.0, target_slab - units_used), 2)
    safe_daily_cap = round(remaining_units / days_left, 2)

    if units_used >= target_slab:
        status_mode = "DANGER"
    elif units_used >= target_slab * 0.8:
        status_mode = "CAUTION"
    else:
        status_mode = "SAFE"

    return {
        "is_configured": is_configured,
        "user": {
            "id": user_id,
            "name": user["name"],
            "email": user["email"],
            "device_token": user["device_token"],
        },
        "profile": {
            "cycle_start_kwh": cycle_start,
            "cycle_start_date": cycle_start_date,
            "target_slab_units": target_slab,
        },
        "summary": {
            "units_used": units_used,
            "remaining_units": remaining_units,
            "daily_avg": daily_avg,
            "days_left": days_left,
            "safe_daily_cap": safe_daily_cap,
            "latest_kwh": latest_kwh,
            "target_slab": target_slab,
            "status_mode": status_mode,
        },
        "readings": list(reversed(enriched)),
    }


@app.post("/api/profile")
def update_profile(
    payload: ProfileUpdateIn,
    eg_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = _require_user(db, eg_session, authorization)
    user_id = int(user["id"])
    if payload.reset_readings:
        db.clear_meter_readings(user_id=user_id)
    configured_flag = True if (payload.cycle_start_kwh is not None) else None
    updated = db.update_user_profile(
        user_id=user_id,
        cycle_start_kwh=payload.cycle_start_kwh,
        cycle_start_date=payload.cycle_start_date,
        target_slab_units=payload.target_slab_units,
        is_configured=configured_flag,
    )
    return {"status": "updated", "profile": updated}


@app.post("/api/reset")
def reset_user_cycle(
    eg_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = _require_user(db, eg_session, authorization)
    updated = db.reset_user_cycle(int(user["id"]))
    return {"status": "reset", "profile": updated}


# ── Per-User Meter Readings (Web + NodeMCU/PZEM Hardware) ─────────────────────

@app.post("/api/reading")
def ingest_meter_reading(
    payload: MeterReadingIn,
    eg_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
    x_device_token: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = None
    if x_device_token:
        user = db.get_user_by_device_token(x_device_token)
    if user is None:
        user = _require_user(db, eg_session, authorization)

    user_id = int(user["id"])
    if payload.cumulative_kwh is not None:
        new_kwh = float(payload.cumulative_kwh)
    elif payload.pulse_count is not None:
        latest = db.get_latest_meter_reading(since_date=user.get("cycle_start_date") or None, user_id=user_id)
        base_kwh = float(latest["cumulative_kwh"]) if latest else float(user["cycle_start_kwh"])
        new_kwh = base_kwh + (payload.pulse_count / float(payload.imp_per_kwh))
    else:
        raise HTTPException(status_code=422, detail="Provide either `cumulative_kwh` or `pulse_count`.")

    saved = db.add_meter_reading(
        cumulative_kwh=new_kwh,
        source=payload.source,
        notes=payload.notes,
        user_id=user_id,
    )
    return {"status": "recorded", "reading": saved}


@app.delete("/api/reading/{reading_id}")
def remove_meter_reading(
    reading_id: int,
    eg_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = _require_user(db, eg_session, authorization)
    deleted = db.delete_meter_reading(reading_id, user_id=int(user["id"]))
    if not deleted:
        raise HTTPException(status_code=404, detail="Reading not found.")
    return {"status": "deleted", "id": reading_id}


@app.post("/api/reading/photo")
@app.post("/api/reading/media")
async def ingest_meter_photo(
    file: UploadFile = File(...),
    auto_save: bool = True,
    rotate_deg: int = 0,
    eg_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    db = SlabGuardDB()
    user = _require_user(db, eg_session, authorization)
    user_id = int(user["id"])
    start_kwh = float(user.get("cycle_start_kwh", 0.0))
    cycle_start_date = str(user.get("cycle_start_date", "") or "")

    latest = db.get_latest_meter_reading(since_date=cycle_start_date or None, user_id=user_id)
    prev_kwh = float(latest["cumulative_kwh"]) if latest else start_kwh

    suffix = Path(file.filename or "meter.jpg").suffix or ".jpg"
    content = await file.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = read_meter_media(tmp_path, last_known_kwh=prev_kwh, rotate_deg=rotate_deg)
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
                f"Detected {detected_val:g} kWh ({raw_delta:+.1f} kWh from {prev_kwh:g} kWh). "
                "Rotate if sideways, enter the exact reading below, or click Save Anyway."
            )
        elif auto_save:
            saved = db.add_meter_reading(
                cumulative_kwh=detected_val,
                source="photo",
                notes="Meter photo",
                user_id=user_id,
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
