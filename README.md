# ElectroGuard — Multi-User Electricity Usage Tracker

A simple, warm, multi-user web app for households to register an account, track daily electricity **Units Used** and **Units Left** (e.g., staying under the 200-unit Protected slab), upload daily meter photos with auto brightness enhancement, and connect a **NodeMCU + PZEM-004T V4.0** hardware sensor via each user's personal device token.

## Key Features
- **Multi-User Accounts:** Anyone can register and log in—every user's billing cycle, meter readings, and hardware device token are completely isolated.
- **Simple, Focused Dashboard:** Shows only what matters—**Units Used**, **Units Left**, daily average, safe daily pace, and reading history.
- **Meter Photo Enhancement & Auto-Read:** Brightens dark/glare LCD screens side-by-side, includes a 1-click **Rotate 90°** option, and pauses on abnormal jumps (`>150 kWh`) for confirmation.
- **Hardware Ready:** Each user gets a unique `X-Device-Token` inside **Settings** so their NodeMCU Amica V2 + PZEM-004T V4.0 posts readings directly to `POST /api/reading`.

## Run Locally in VS Code (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-render.txt
copy .env.example .env
# Paste your GEMINI_API_KEY in .env (optional for photo auto-read)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Open **`http://127.0.0.1:8000`** in your browser and click **Create Account**.

## Push to GitHub & Deploy on Render
```powershell
git add .
git commit -m "Launch multi-user ElectroGuard"
git push origin main
```
On Render, keep `GEMINI_API_KEY` in **Environment Variables**—Render redeploys automatically via Docker.
