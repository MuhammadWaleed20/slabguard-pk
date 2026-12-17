# ⚡ Slab-Guard PK — Weather-Aware Pure ML Electricity Advisor

A complete, real-life electricity monitoring, forecasting, and **200-unit slab-cliff protection** system built for Pakistani households (IESCO, LESCO, MEPCO, KE, etc.).

## What It Does
1. **Live Weather Integration (Open-Meteo API — Free, No API Key):** Pulls up to 16 days of daily max/min temperature, humidity, rainfall, heat index, and weather conditions (*Clear, Rain, Heatwave, Fog/Smog*) for your Pakistani city.
2. **Pure Classical ML Forecasting:** Uses **LightGBM** (with `scikit-learn` fallback) to train three chronological quantile models (**P10 Best Case / P50 Expected / P90 Worst Case**) using weather physics (Cooling/Heating Degree Days, Heat Index), calendar cycles, and causal habit lags.
3. **Pakistan 200-Unit Slab-Cliff Engine:** Models the **Protected (≤200 units)** vs. **Non-Protected (>200 units)** jump, calculates exact rupee savings for staying under 200, and warns about the 6-month protected status loss.
4. **Actionable Daily Usage Mode:** Outputs **SAFE (Green)**, **CAUTION (Yellow)**, or **SLAB DANGER (Red)** with your exact safe daily unit cap and concrete Pakistani appliance cutbacks (Inverter AC, iron, water motor, geyser).
5. **Automated Meter Reading Ready:** Includes a production **FastAPI** ingestion endpoint (`POST /api/reading`), ready-to-flash **ESP32 LED blink sensor firmware** (`hardware/esp32_led_reader.ino`), and an optional phone-photo OCR helper (`scripts/meter_photo_ocr.py`).
6. **Energy-Waste Anomaly Detection:** Uses **Isolation Forest** to spot abnormal days where an appliance wasted electricity.

## Quick Start (Windows PowerShell / VS Code)

```powershell
# 1. Unzip and enter the folder
cd slabguard-pk

# 2. Create & activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Initialize SQLite database & train Pure ML models
python scripts/bootstrap.py

# 5. Launch the real-life dashboard
streamlit run app.py
```

### Optional: Start the Automated Meter-Reading API Server
Open a second terminal (with `.venv` active):
```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API docs will be available at `http://127.0.0.1:8000/docs`.

## Automated Meter Reading (ESP32 LED Blink Sensor)
1. Open `hardware/esp32_led_reader.ino` in Arduino IDE.
2. Set your `WIFI_SSID`, `WIFI_PASSWORD`, and your laptop/server local IP in `API_URL`.
3. Tape a small LDR/photodiode sensor on the **outside glass** of your digital meter over the blinking red `3200 imp/kWh` LED (never open or tamper with the meter seal).
4. The ESP32 posts live unit counts every 5 minutes straight into SQLite.

## Run Tests
```powershell
python -m unittest tests/test_system.py -v
```
