# ElectroGuard — Multi-User Electricity Usage Tracker

A clean, production-ready multi-user web app for households to register an account, track **Units Used** and **Units Left**, upload daily meter photos with auto brightness enhancement, and connect a **NodeMCU + PZEM-004T V4.0** hardware sensor via each user's personal device token.

## Production Database (PostgreSQL — Neon / Supabase)
ElectroGuard automatically uses **PostgreSQL** whenever `DATABASE_URL` is set (in `.env` locally or in Render **Environment Variables**), and falls back to local **SQLite (`data/slabguard.db`)** when `DATABASE_URL` is empty.

### Free Production PostgreSQL Setup (Neon — 2 Minutes, No Credit Card)
1. Sign up free at **[neon.tech](https://neon.tech)** → **Create Project** (`electroguard`).
2. Copy the **Connection String** (looks like `postgresql://neondb_owner:...@ep-...neon.tech/neondb?sslmode=require`).
3. Paste it into:
   - Your local **`.env`** file: `DATABASE_URL=postgresql://...`
   - Your **Render → Environment Variables**: Key = `DATABASE_URL`, Value = `postgresql://...`
4. Open `https://<your-render-app>.onrender.com/api/health` — it will show `"database": "postgresql"`, and you can browse live `users` and `meter_readings` directly in Neon's **Tables** tab!

## Run Locally in VS Code (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-render.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Open **`http://127.0.0.1:8000`**.
