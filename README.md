# ElectroGuard — Multi-User Electricity Usage Tracker

A clean, production-ready multi-user web app for households to register an account (email/password or **Continue with Google**), recover forgotten passwords, track **Units Used** and **Units Left**, upload daily meter photos with auto brightness enhancement, and connect a **NodeMCU + PZEM-004T V4.0** hardware sensor via each user's personal device token.

## Production Database (PostgreSQL — Neon / Supabase)
ElectroGuard automatically uses **PostgreSQL** whenever `DATABASE_URL` is set (in `.env` locally or in Render **Environment Variables**), and falls back to local **SQLite (`data/slabguard.db`)** when `DATABASE_URL` is empty.

### Free Production PostgreSQL Setup (Neon — 2 Minutes, No Credit Card)
1. Sign up free at **[neon.tech](https://neon.tech)** → **Create Project**.
2. Copy the **Connection String** (`postgresql://neondb_owner:...@ep-...neon.tech/neondb?sslmode=require`).
3. Paste it into your local **`.env`** and your **Render → Environment Variables** (`DATABASE_URL`).
4. Open `/api/health` — it will show `"database": "postgresql"`.

## Continue with Google Setup (`GOOGLE_CLIENT_ID`)
1. Open **[Google Cloud Console → Credentials](https://console.cloud.google.com/apis/credentials)** → **Create Credentials → OAuth client ID → Web application**.
2. Under **Authorized JavaScript origins**, add:
   - `http://127.0.0.1:8000`
   - `http://localhost:8000`
   - `https://<your-render-app>.onrender.com`
3. Copy the **Client ID** (`...apps.googleusercontent.com`) and set `GOOGLE_CLIENT_ID` in `.env` and Render **Environment Variables**.

## Password Recovery Email (Optional Gmail SMTP)
- **Works out of the box**: Even without SMTP configured, clicking **Forgot password?** generates a secure, SHA-256 hashed 6-digit code (15-minute expiry) and displays it on-screen for immediate testing.
- **To send real recovery emails**: Set `SMTP_HOST=smtp.gmail.com`, `SMTP_PORT=587`, `SMTP_USER=<your-gmail>`, and `SMTP_PASS=<16-char Google App Password>` in `.env` / Render.

## Run Locally in VS Code (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-render.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Open **`http://127.0.0.1:8000`**.
