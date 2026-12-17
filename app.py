"""Slab-Guard PK — Production Streamlit Dashboard for Weather-Aware Electricity Slab Protection."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from slabguard.advisor import generate_slab_advice
from slabguard.config import MODEL_BUNDLE_PATH, PAKISTAN_CITIES
from slabguard.database import SlabGuardDB
from slabguard.ml.anomaly import EnergyAnomalyDetector
from slabguard.ml.data_generator import generate_pakistani_household_dataset
from slabguard.ml.forecaster import ElectricityForecaster
from slabguard.tariff import PakistanTariffEngine
from slabguard.weather import fetch_weather_forecast

st.set_page_config(
    page_title="Slab-Guard PK | Smart Electricity Advisor",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def init_system() -> tuple[SlabGuardDB, PakistanTariffEngine]:
    db = SlabGuardDB()
    if db.get_daily_usage_df().empty:
        seed_df = generate_pakistani_household_dataset(days=730)
        db.upsert_daily_usage_df(seed_df)
    tariff = PakistanTariffEngine()
    return db, tariff


def get_forecaster(db: SlabGuardDB) -> ElectricityForecaster:
    forecaster = ElectricityForecaster()
    if MODEL_BUNDLE_PATH.exists():
        return forecaster.load()
    df = db.get_daily_usage_df()
    forecaster.fit(df)
    forecaster.save()
    return forecaster


db, tariff_engine = init_system()
profile = db.get_profile()
forecaster = get_forecaster(db)

# ── Sidebar Controls ──────────────────────────────────────────────────────────
st.sidebar.title("⚡ Slab-Guard PK")
st.sidebar.caption("Weather-Aware Pure ML Electricity Advisor")

city_names = list(PAKISTAN_CITIES.keys())
default_city_idx = city_names.index(profile["city"]) if profile["city"] in city_names else 0
selected_city = st.sidebar.selectbox("City (Live Weather API)", city_names, index=default_city_idx)
billing_day = st.sidebar.slider("Billing Month Start Day", 1, 28, int(profile["billing_start_day"]))
target_slab = st.sidebar.selectbox("Target Safe Limit (Units)", [200, 300, 100], index=0)

if st.sidebar.button("Save Household Settings", use_container_width=True):
    db.update_profile(city=selected_city, billing_start_day=billing_day, target_slab_units=target_slab)
    st.sidebar.success("Saved settings.")

cycle = db.get_current_cycle_units(billing_start_day=billing_day)

st.sidebar.markdown("### Live / What-If Simulation")
use_override = st.sidebar.checkbox("Simulate custom units & days left", value=False)
if use_override:
    units_used = st.sidebar.number_input("Units Used So Far (kWh)", min_value=0.0, max_value=1500.0, value=128.0, step=1.0)
    days_left = st.sidebar.slider("Days Left in Billing Cycle", 1, 30, 12)
else:
    units_used = float(cycle["units_used"])
    days_left = max(1, int(cycle["days_left"]))

# Fetch live Open-Meteo weather forecast and run Pure ML recursive forecast
history_df = db.get_daily_usage_df()
weather_df = fetch_weather_forecast(city=selected_city, days=max(7, days_left))
forecast_df = forecaster.forecast_days(history_df, weather_df)
advice = generate_slab_advice(
    units_used_so_far=units_used,
    days_left=days_left,
    forecast_df=forecast_df,
    tariff_engine=tariff_engine,
    target_slab=target_slab,
)

# ── Main Header ───────────────────────────────────────────────────────────────
st.title("⚡ Slab-Guard PK — Electricity & 200-Unit Cliff Advisor")
weather_src = weather_df["weather_source"].iloc[0] if not weather_df.empty else "offline"
st.caption(
    f"City: **{selected_city}** | Weather feed: **{'Live Open-Meteo API' if weather_src == 'open_meteo_live' else 'Offline Seasonal Fallback'}** | "
    f"ML Engine: **{forecaster.engine_name}** | Cycle: **{cycle['cycle_start']} → {cycle['cycle_end']}**"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🎯 Slab Guard & Advice",
        "🌦️ Weather & ML Forecast",
        "📟 Meter Reading & Auto-Sync",
        "🚨 Waste Anomalies",
        "🧾 Tariff Slabs",
    ]
)

# ── TAB 1: Slab Guard & Daily Advisor ─────────────────────────────────────────
with tab1:
    mode = advice["mode"]
    if mode == "SAFE":
        st.success(f"**SAFE MODE — {advice['headline']}**")
    elif mode == "CAUTION":
        st.warning(f"**CAUTION MODE — {advice['headline']}**")
    elif mode == "SLAB_DANGER":
        st.error(f"**SLAB DANGER — {advice['headline']}**")
    else:
        st.error(f"**SLAB CROSSED — {advice['headline']}**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Units Used So Far", f"{advice['units_used_so_far']:.1f} kWh", f"{advice['days_left']} days left")
    c2.metric(
        "ML Projected Month-End",
        f"{advice['projected_total_p50']:.1f} kWh",
        f"Range: {advice['projected_total_p10']:.0f}–{advice['projected_total_p90']:.0f} kWh",
    )
    c3.metric(
        f"Risk of Crossing {target_slab}",
        f"{advice['crossing_probability_pct']:.0f}%",
        f"Recommended: {advice['recommended_usage_level']} usage",
    )
    bill_info = advice["bill_analysis"]
    c4.metric(
        "Potential Savings",
        f"Rs. {bill_info['immediate_savings_pkr']:,.0f}",
        f"Est. Bill: Rs. {bill_info['predicted_bill_pkr']:,.0f}",
    )

    col_left, col_right = st.columns([1.1, 1.0])
    with col_left:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=advice["projected_total_p50"],
                delta={"reference": target_slab, "increasing": {"color": "#d93025"}, "decreasing": {"color": "#188038"}},
                title={"text": f"Projected Month-End Units vs {target_slab}-Unit Cliff"},
                gauge={
                    "axis": {"range": [0, max(320, int(advice["projected_total_p90"] + 30))]},
                    "bar": {"color": "#1a73e8"},
                    "steps": [
                        {"range": [0, target_slab - 20], "color": "#e6f4ea"},
                        {"range": [target_slab - 20, target_slab], "color": "#fef7e0"},
                        {"range": [target_slab, max(320, int(advice["projected_total_p90"] + 30))], "color": "#fce8e6"},
                    ],
                    "threshold": {"line": {"color": "#d93025", "width": 4}, "thickness": 0.8, "value": target_slab},
                },
            )
        )
        gauge.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(gauge, use_container_width=True)

    with col_right:
        st.subheader("Daily Target & Weather Impact")
        st.info(f"**Weather Outlook:** {advice['weather_outlook']}")
        st.write(
            f"- **Expected Daily Burn (ML):** `{advice['expected_daily_burn_kwh']:.2f} units/day`\n"
            f"- **Safe Daily Cap (to stay ≤ {target_slab - 2}):** `{advice['safe_daily_allowance_kwh']:.2f} units/day`\n"
            f"- **Daily Cut Needed:** `{advice['daily_cut_needed_kwh']:.2f} units/day`\n"
            f"- **Effective Rate If Crossed vs Safe:** `Rs. {bill_info['predicted_effective_rate']:.2f}/unit` vs `Rs. {bill_info['safe_effective_rate']:.2f}/unit`"
        )
        if advice["projected_total_p50"] > 200 and target_slab == 200:
            st.warning(
                f"Crossing 200 units can remove **Protected** status for up to "
                f"**{bill_info['protected_loss_months']} months**, multiplying future bills too."
            )

    st.subheader("Concrete Appliance Action Plan")
    for act in advice["appliance_actions"]:
        st.markdown(f"- **{act['action']}** *(saves ~{act['estimated_saving_kwh']:.1f} units/day)* — {act['reason']}")

# ── TAB 2: Weather & Daily ML Forecast ────────────────────────────────────────
with tab2:
    st.subheader(f"Next {len(forecast_df)} Days: Weather Forecast & Predicted Daily Units")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=forecast_df["usage_date"],
            y=forecast_df["pred_p90_kwh"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            name="P90 High",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["usage_date"],
            y=forecast_df["pred_p10_kwh"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(26, 115, 232, 0.16)",
            name="P10–P90 Uncertainty Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["usage_date"],
            y=forecast_df["pred_p50_kwh"],
            mode="lines+markers",
            line=dict(color="#1a73e8", width=3),
            name="Predicted Units (P50)",
        )
    )
    fig.add_hline(
        y=advice["safe_daily_allowance_kwh"],
        line_dash="dash",
        line_color="#d93025",
        annotation_text=f"Safe Daily Cap ({advice['safe_daily_allowance_kwh']:.1f} kWh)",
    )
    fig.update_layout(height=370, xaxis_title="Date", yaxis_title="Predicted Daily Units (kWh)")
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

    if forecaster.metrics:
        st.subheader("Pure ML Model Evaluation (Chronological Holdout)")
        m = forecaster.metrics
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("MAE", f"{m['mae_kwh']:.2f} kWh/day")
        mc2.metric("RMSE", f"{m['rmse_kwh']:.2f} kWh/day")
        mc3.metric("R² Score", f"{m['r2_score']:.3f}")
        mc4.metric("MAPE", f"{m['mape_pct']:.1f}%")

# ── TAB 3: Meter Reading & Automated ESP32 Sync ───────────────────────────────
with tab3:
    st.subheader("Log Meter Reading (Manual or Automated ESP32)")
    col_a, col_b = st.columns(2)
    with col_a:
        with st.form("log_meter_form"):
            st.markdown("**1. Log Today's Units Directly**")
            log_date = st.date_input("Date", value=date.today())
            log_kwh = st.number_input("Units Consumed on This Day (kWh)", min_value=0.1, max_value=100.0, value=6.2, step=0.1)
            submitted = st.form_submit_button("Save Daily Reading")
            if submitted:
                today_w = weather_df.iloc[0]
                row = pd.DataFrame(
                    [
                        {
                            "usage_date": log_date.isoformat(),
                            "units_kwh": log_kwh,
                            "temp_max_c": float(today_w["temp_max_c"]),
                            "temp_min_c": float(today_w["temp_min_c"]),
                            "humidity_pct": float(today_w["humidity_pct"]),
                            "weather_type": str(today_w["weather_type"]),
                            "precipitation_mm": float(today_w["precipitation_mm"]),
                            "source": "manual_ui",
                        }
                    ]
                )
                db.upsert_daily_usage_df(row)
                st.success(f"Saved {log_kwh:.1f} kWh for {log_date.isoformat()}. Refreshing forecast...")
                st.rerun()

    with col_b:
        with st.form("log_cumulative_form"):
            st.markdown("**2. Log Cumulative Meter Screen Reading**")
            latest = db.get_latest_meter_reading()
            default_val = float(latest["cumulative_kwh"]) + 6.0 if latest else 10125.0
            cum_kwh = st.number_input("Meter Display Reading (kWh)", min_value=0.0, value=default_val, step=0.5)
            note = st.text_input("Optional Note", placeholder="Evening meter check")
            if st.form_submit_button("Record Cumulative Reading"):
                res = db.add_meter_reading(cumulative_kwh=cum_kwh, source="manual_ui", notes=note)
                st.success(f"Recorded {res['cumulative_kwh']} kWh (Delta: {res['delta_kwh']} kWh)")

    st.markdown("### Automated ESP32 Meter-Reader Endpoint")
    st.code(
        'curl -X POST http://127.0.0.1:8000/api/reading \\\n'
        '  -H "Content-Type: application/json" \\\n'
        '  -H "X-API-Token: slabguard-dev-token" \\\n'
        '  -d \'{"pulse_count": 3200, "imp_per_kwh": 3200, "source": "esp32_led"}\'',
        language="bash",
    )

# ── TAB 4: Waste Anomalies & Retraining ───────────────────────────────────────
with tab4:
    st.subheader("Abnormal Electricity-Waste Detection (Isolation Forest)")
    detector = EnergyAnomalyDetector()
    recent_90 = history_df.tail(90).copy()
    analyzed = detector.detect(recent_90)
    anoms = analyzed[analyzed["is_anomaly"]]

    anom_fig = go.Figure()
    anom_fig.add_trace(
        go.Scatter(x=analyzed["usage_date"], y=analyzed["units_kwh"], mode="lines", name="Daily Units (kWh)")
    )
    if not anoms.empty:
        anom_fig.add_trace(
            go.Scatter(
                x=anoms["usage_date"],
                y=anoms["units_kwh"],
                mode="markers",
                marker=dict(color="#d93025", size=11, symbol="diamond"),
                name="Waste Spike Detected",
                text=anoms["anomaly_reason"],
            )
        )
    anom_fig.update_layout(height=340, xaxis_title="Date", yaxis_title="Units (kWh)")
    st.plotly_chart(anom_fig, use_container_width=True)

    if not anoms.empty:
        st.dataframe(
            anoms[["usage_date", "units_kwh", "temp_max_c", "weather_type", "anomaly_reason"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No abnormal waste spikes detected in the last 90 days.")

    if st.button("Retrain Pure ML Models on Latest Data"):
        metrics = forecaster.fit(db.get_daily_usage_df())
        forecaster.save()
        detector.fit(db.get_daily_usage_df()).save()
        st.success(f"Retrained ({metrics.engine}) — MAE: {metrics.mae_kwh:.2f} kWh/day, R²: {metrics.r2_score:.3f}")

# ── TAB 5: Tariff Slab Simulator ──────────────────────────────────────────────
with tab5:
    st.subheader("Pakistan Slab-Cliff Bill Simulator")
    sim_units = st.slider("Test Monthly Units (watch the 200-unit jump!)", 10, 500, 205)
    b = tariff_engine.calculate_bill(sim_units)
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Category", b.category)
    sc2.metric("Energy Charges", f"Rs. {b.energy_charges_pkr:,.0f}")
    sc3.metric("Total Bill (incl. taxes)", f"Rs. {b.total_bill_pkr:,.0f}")
    sc4.metric("Effective Rate", f"Rs. {b.effective_rate_per_unit:.2f}/unit")

    # Show visual cliff curve from 50 to 350 units
    xs = list(range(50, 355, 5))
    ys = [tariff_engine.calculate_bill(u).total_bill_pkr for u in xs]
    cliff_fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#d93025", width=3)))
    cliff_fig.add_vline(x=200, line_dash="dash", annotation_text="200-Unit Protected Cliff")
    cliff_fig.update_layout(height=320, xaxis_title="Monthly Units (kWh)", yaxis_title="Estimated Total Bill (PKR)")
    st.plotly_chart(cliff_fig, use_container_width=True)
