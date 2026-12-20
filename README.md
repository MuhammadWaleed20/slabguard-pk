# ⚡ Slab-Guard PK — Daily Meter Photo & 200-Unit Tracker

A clean, fast web app for Pakistani households (IESCO, LESCO, MEPCO, KE) to upload a **daily electricity meter photo or 30-second video**, automatically brighten/enhance the LCD screen, read cumulative `kWh` via **Gemini Vision with 4-model failover**, and track daily consumption so you stay safely under the **200-unit Protected slab cliff**.

*(Ready for future hardware too: when your NodeMCU + PZEM-004T arrives, it posts straight into the same `POST /api/reading` endpoint.)*

## Key Features
- **Auto Brightness, Contrast & Glare Enhancement:** Automatically adjusts gamma, boosts LAB-space CLAHE contrast, and sharpens 7-segment LCD digits—displaying the enhanced image side-by-side so you can verify your reading easily.
- **4-Model Gemini Vision Failover (1 Primary + 3 Spares):** Uses `gemini-3.6-flash` → `gemini-3.5-flash-lite` → `gemini-3.8-flash` → `gemini-flash-latest`. If any model hits rate limits or errors, it automatically switches to the next spare.
- **Daily Consumption & 200-Unit Protection:** Automatically computes daily units (`+kWh`), cycle total, remaining safe headroom, safe daily cap, and live Open-Meteo city weather.
- **`.env` Ready & Safe for GitHub:** Loads `GEMINI_API_KEY` automatically from `.env` locally (ignored by `.gitignore`) or from Render Environment Variables in production.

## Local Setup (Windows PowerShell)
```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements-render.txt

# 3. Create your local .env file and paste your free key from https://aistudio.google.com/apikey
copy .env.example .env
# Open .env and replace GEMINI_API_KEY=... with your real key

# 4. Initialize database & ML model (one-time)
python scripts/bootstrap.py

# 5. Run the web app
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Open **`http://127.0.0.1:8000`** in your browser.

## Deploy to GitHub & Render
1. Push your repo to GitHub (`.env` is safely ignored by `.gitignore`):
   ```powershell
   git add .
   git commit -m "Clean Slab-Guard PK v2 with daily photo tracker and 4-model Gemini failover"
   git push
   ```
2. On **[dashboard.render.com](https://dashboard.render.com)** → **New +** → **Web Service** → connect your repo → choose **Docker** (Free tier).
3. In Render **Environment Variables**, add:
   - `GEMINI_API_KEY` = *(your key from Google AI Studio)*
4. Click **Deploy web service**. Once Live, open your `https://...onrender.com` link on your phone and upload a meter photo daily!

## Run Tests
```powershell
python -m unittest tests/test_system.py -v
```
