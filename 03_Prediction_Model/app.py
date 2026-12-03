import json
import urllib.request
from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Flight Delay Risk Forecaster | Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dashboard Design System (Executive Teal & Slate Analytics Theme)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Canvas & Layout */
    .stApp {
        background-color: #eef3f0;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.8rem;
        max-width: 1440px;
    }
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d2f33 0%, #103e42 100%);
        border-right: 1px solid #1b5257;
    }
    [data-testid="stSidebar"] * {
        color: #eef5f3;
    }
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div,
    [data-testid="stSidebar"] .stDateInput input {
        background-color: #164b50 !important;
        color: #ffffff !important;
        border-color: #27686e !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] svg {
        fill: #cfe4e0 !important;
    }
    /* Dashboard Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border: 1px solid #dbe5df !important;
        border-radius: 14px !important;
        box-shadow: 0 3px 12px rgba(15, 45, 48, 0.05);
        padding: 0.35rem 0.45rem;
    }
    /* Top Executive Banner */
    .dash-banner {
        background: linear-gradient(135deg, #0b2c30 0%, #0f4c52 60%, #156660 100%);
        color: #ffffff;
        padding: 1.15rem 1.5rem;
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(11, 44, 48, 0.16);
        margin-bottom: 0.9rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .dash-title {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.15;
    }
    .dash-subtitle {
        font-size: 0.88rem;
        color: #cde3df;
        margin-top: 0.25rem;
    }
    .dash-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }
    .dash-pill {
        background: rgba(255, 255, 255, 0.13);
        border: 1px solid rgba(255, 255, 255, 0.22);
        padding: 0.32rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #f4fbf9;
    }
    .dash-pill-live {
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid rgba(52, 211, 153, 0.45);
        color: #a7f3d0;
    }
    /* KPI Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #dbe5df;
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 3px 10px rgba(15, 45, 48, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #5b7274;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #102a2d;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #52686a;
        margin-top: 0.35rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.18rem 0.62rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-left: 0.35rem;
        vertical-align: middle;
    }
    .section-kicker {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #0f766e;
        font-weight: 700;
        margin-bottom: 0.1rem;
    }
    .section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #102a2d;
        margin-bottom: 0.4rem;
    }
    /* Factor Bars */
    .factor-row {
        margin-bottom: 0.55rem;
    }
    .factor-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        font-weight: 600;
        color: #1f3b3e;
        margin-bottom: 0.18rem;
    }
    .factor-track {
        background: #e6efeb;
        border-radius: 999px;
        height: 8px;
        overflow: hidden;
    }
    .factor-fill {
        height: 100%;
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "flight_delay_model.joblib"
META_PATH = BASE_DIR / "model_metadata.json"
DATA_PATH = BASE_DIR.parent / "02_Python_notebook" / "flight_weather_complete.csv"
LEGACY_HTML_PATH = BASE_DIR.parent / "02_Python_notebook" / "dashboard.html"

AIRPORT_COORDS = {
    "DEL": (28.5562, 77.1000),
    "BOM": (19.0896, 72.8656),
    "BLR": (13.1986, 77.7066),
    "MAA": (12.9941, 80.1709),
    "HYD": (17.2403, 78.4294),
    "CCU": (22.6547, 88.4467),
    "AMD": (23.0772, 72.6347),
    "PNQ": (18.5822, 73.9197),
}


def _train_fallback_pipeline(meta: dict):
    """Rebuild the tuned Gradient Boosting pipeline if pickled sklearn versions differ in cloud deployment."""
    df = pd.read_csv(DATA_PATH)
    op = df[df["cancelled"] == 0].copy()
    op["scheduled"] = pd.to_datetime(op["scheduled"])
    op = op.sort_values("scheduled").reset_index(drop=True)
    op["hour"] = op["scheduled"].dt.hour
    op["weekday"] = op["scheduled"].dt.dayofweek
    op["month"] = op["scheduled"].dt.month
    op["is_monsoon"] = op["month"].isin([6, 7, 8, 9]).astype(int)
    op["hour_sin"] = np.sin(2 * np.pi * op["hour"] / 24.0)
    op["hour_cos"] = np.cos(2 * np.pi * op["hour"] / 24.0)
    op["day_sin"] = np.sin(2 * np.pi * op["weekday"] / 7.0)
    op["day_cos"] = np.cos(2 * np.pi * op["weekday"] / 7.0)
    op["month_sin"] = np.sin(2 * np.pi * (op["month"] - 1) / 12.0)
    op["month_cos"] = np.cos(2 * np.pi * (op["month"] - 1) / 12.0)

    cat_cols = meta["cat_cols"]
    num_cols = meta["num_cols"]
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
        ]
    )
    pipe = Pipeline([
        ("pre", pre),
        ("clf", GradientBoostingClassifier(**meta["best_params"], random_state=42)),
    ])
    pipe.fit(op[cat_cols + num_cols], op["is_delayed"].astype(int))
    return pipe


@st.cache_resource
def load_model_and_meta():
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    try:
        import warnings
        from sklearn.exceptions import InconsistentVersionWarning

        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(MODEL_PATH)
    except Exception:
        model = _train_fallback_pipeline(meta)
    return model, meta


@st.cache_data
def load_history():
    df = pd.read_csv(DATA_PATH)
    df["scheduled"] = pd.to_datetime(df["scheduled"])
    df["hour"] = df["scheduled"].dt.hour
    df["weekday"] = df["scheduled"].dt.dayofweek
    df["month"] = df["scheduled"].dt.month
    return df


def build_feature_frame(
    route: str,
    carrier: str,
    aircraft_type: str,
    dep_date: date,
    dep_hour: int,
    condition: str,
    precip: float,
    visibility: float,
    wind: float,
    route_meta: dict,
) -> pd.DataFrame:
    rm = route_meta[route]
    weekday = dep_date.weekday()
    month = dep_date.month
    return pd.DataFrame(
        [
            {
                "route": route,
                "origin": rm["origin"],
                "destination": rm["destination"],
                "carrier": carrier,
                "aircraft_type": aircraft_type,
                "condition": condition,
                "flight_distance_km": rm["flight_distance_km"],
                "precipitation_mm": float(precip),
                "visibility_km": float(visibility),
                "wind_speed_kmh": float(wind),
                "hour_sin": np.sin(2 * np.pi * dep_hour / 24.0),
                "hour_cos": np.cos(2 * np.pi * dep_hour / 24.0),
                "day_sin": np.sin(2 * np.pi * weekday / 7.0),
                "day_cos": np.cos(2 * np.pi * weekday / 7.0),
                "month_sin": np.sin(2 * np.pi * (month - 1) / 12.0),
                "month_cos": np.cos(2 * np.pi * (month - 1) / 12.0),
                "is_monsoon": int(month in [6, 7, 8, 9]),
            }
        ]
    )


def risk_classification(prob: float, cutoffs: dict) -> tuple[str, str, str, str]:
    if prob >= cutoffs["medium_max"]:
        return (
            "High Risk",
            "#dc2626",
            "#fee2e2",
            "High probability of >30 min delay. Consider an earlier departure or safer carrier.",
        )
    if prob >= cutoffs["low_max"]:
        return (
            "Medium Risk",
            "#d97706",
            "#fef3c7",
            "Moderate delay risk (above the 16.5% network average). Monitor origin weather.",
        )
    return (
        "Low Risk",
        "#059669",
        "#d1fae5",
        "Favorable travel profile — expected delay risk is low.",
    )


def map_wmo_to_condition(wmo_code: int, precip_mm: float, vis_km: float) -> str:
    if wmo_code in (95, 96, 99):
        return "Thunderstorm"
    if wmo_code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82) or precip_mm >= 0.4:
        return "Rain"
    if wmo_code in (45, 48) or vis_km <= 1.5:
        return "Fog"
    if wmo_code in (2, 3):
        return "Cloudy"
    return "Clear"


def fetch_live_airport_weather(iata_code: str) -> dict | None:
    if iata_code not in AIRPORT_COORDS:
        return None
    lat, lon = AIRPORT_COORDS[iata_code]
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=precipitation,visibility,wind_speed_10m,weather_code&timezone=Asia%2FKolkata"
    )
    try:
        with urllib.request.urlopen(url, timeout=4) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        cur = payload.get("current", {})
        precip = round(float(cur.get("precipitation", 0.0)), 1)
        vis_km = round(min(max(float(cur.get("visibility", 10000.0)) / 1000.0, 0.1), 25.0), 1)
        wind = round(float(cur.get("wind_speed_10m", 10.0)), 1)
        cond = map_wmo_to_condition(int(cur.get("weather_code", 0)), precip, vis_km)
        return {
            "condition": cond,
            "precipitation_mm": precip,
            "visibility_km": vis_km,
            "wind_speed_kmh": wind,
            "observed_at": cur.get("time", ""),
        }
    except Exception:
        return None


model, meta = load_model_and_meta()
df_all = load_history()
op_all = df_all[df_all["cancelled"] == 0].copy()
op_all["is_delayed"] = op_all["is_delayed"].astype(int)
network_ontime = (1.0 - op_all["is_delayed"].mean()) * 100.0

route_carrier_hours = {
    r: {c: sorted(cg["hour"].unique().tolist()) for c, cg in g.groupby("carrier")}
    for r, g in op_all.groupby("route")
}

routes = sorted(meta["route_carriers"].keys())
conditions = sorted(meta["weather_defaults"].keys())

# Session state initialization
if "route_sel" not in st.session_state:
    st.session_state["route_sel"] = "DEL - CCU" if "DEL - CCU" in routes else routes[0]
if "carrier_sel" not in st.session_state:
    st.session_state["carrier_sel"] = meta["route_carriers"][st.session_state["route_sel"]][0]
if "aircraft_sel" not in st.session_state:
    r0, c0 = st.session_state["route_sel"], st.session_state["carrier_sel"]
    st.session_state["aircraft_sel"] = meta["route_carrier_aircraft"][r0][c0][0]
if "date_sel" not in st.session_state:
    st.session_state["date_sel"] = date(2025, 7, 18)
if "hour_sel" not in st.session_state:
    st.session_state["hour_sel"] = 17
if "cond_sel" not in st.session_state:
    st.session_state["cond_sel"] = "Rain" if "Rain" in conditions else conditions[0]
if "precip_val" not in st.session_state:
    d0 = meta["weather_defaults"][st.session_state["cond_sel"]]
    st.session_state["precip_val"] = float(d0["precipitation_mm"])
    st.session_state["vis_val"] = float(d0["visibility_km"])
    st.session_state["wind_val"] = float(d0["wind_speed_kmh"])
if "live_weather_note" not in st.session_state:
    st.session_state["live_weather_note"] = ""


def on_route_change():
    r = st.session_state["route_sel"]
    c = meta["route_carriers"][r][0]
    st.session_state["carrier_sel"] = c
    st.session_state["aircraft_sel"] = meta["route_carrier_aircraft"][r][c][0]
    st.session_state["hour_sel"] = route_carrier_hours[r][c][0]
    st.session_state["live_weather_note"] = ""


def on_carrier_change():
    r = st.session_state["route_sel"]
    c = st.session_state["carrier_sel"]
    st.session_state["aircraft_sel"] = meta["route_carrier_aircraft"][r][c][0]
    st.session_state["hour_sel"] = route_carrier_hours[r][c][0]


def on_condition_change():
    defs = meta["weather_defaults"][st.session_state["cond_sel"]]
    st.session_state["precip_val"] = float(defs["precipitation_mm"])
    st.session_state["vis_val"] = float(defs["visibility_km"])
    st.session_state["wind_val"] = float(defs["wind_speed_kmh"])
    st.session_state["live_weather_note"] = ""


def apply_preset(route: str, dep_date: date, hour: int, cond: str):
    st.session_state["route_sel"] = route
    c = meta["route_carriers"][route][-1] if cond in ("Rain", "Thunderstorm") else meta["route_carriers"][route][0]
    st.session_state["carrier_sel"] = c
    st.session_state["aircraft_sel"] = meta["route_carrier_aircraft"][route][c][0]
    st.session_state["date_sel"] = dep_date
    st.session_state["hour_sel"] = hour
    st.session_state["cond_sel"] = cond
    defs = meta["weather_defaults"][cond]
    st.session_state["precip_val"] = float(defs["precipitation_mm"])
    st.session_state["vis_val"] = float(defs["visibility_km"])
    st.session_state["wind_val"] = float(defs["wind_speed_kmh"])
    st.session_state["live_weather_note"] = ""


def apply_live_weather():
    origin_code = meta["route_meta"][st.session_state["route_sel"]]["origin"]
    live = fetch_live_airport_weather(origin_code)
    if live:
        st.session_state["cond_sel"] = live["condition"]
        st.session_state["precip_val"] = float(min(max(live["precipitation_mm"], 0.0), 50.0))
        st.session_state["vis_val"] = float(min(max(live["visibility_km"], 0.1), 25.0))
        st.session_state["wind_val"] = float(min(max(live["wind_speed_kmh"], 0.0), 70.0))
        st.session_state["date_sel"] = date.today()
        st.session_state["hour_sel"] = datetime.now().hour
        st.session_state["live_weather_note"] = (
            f"Live Open-Meteo weather loaded for {origin_code} (observed {live['observed_at']} IST)."
        )
    else:
        st.session_state["live_weather_note"] = "Live weather API unreachable; using forecast sliders."


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛫 Flight & Weather Setup")
    st.caption("Dashboard updates instantaneously on every selection.")

    selected_route = st.selectbox("Corridor (Origin → Dest)", routes, key="route_sel", on_change=on_route_change)
    rm = meta["route_meta"][selected_route]
    st.caption(f"📍 {rm['origin_city']} → {rm['destination_city']} · {int(rm['flight_distance_km'])} km")

    carriers = meta["route_carriers"][selected_route]
    if st.session_state["carrier_sel"] not in carriers:
        st.session_state["carrier_sel"] = carriers[0]
    selected_carrier = st.selectbox("Airline / Carrier", carriers, key="carrier_sel", on_change=on_carrier_change)

    aircrafts = meta["route_carrier_aircraft"][selected_route][selected_carrier]
    if st.session_state["aircraft_sel"] not in aircrafts:
        st.session_state["aircraft_sel"] = aircrafts[0]
    selected_aircraft = st.selectbox("Aircraft Type", aircrafts, key="aircraft_sel")

    selected_date = st.date_input("Departure Date (IST)", key="date_sel")
    selected_hour = st.slider("Departure Hour (IST)", min_value=0, max_value=23, key="hour_sel", format="%02d:00")

    st.divider()
    st.markdown("### 🌦️ Origin Weather")
    selected_condition = st.selectbox("Condition", conditions, key="cond_sel", on_change=on_condition_change)
    precip = st.slider("Precipitation (mm)", min_value=0.0, max_value=50.0, step=0.5, key="precip_val")
    visibility = st.slider("Visibility (km)", min_value=0.1, max_value=25.0, step=0.2, key="vis_val")
    wind = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=70.0, step=0.5, key="wind_val")

    st.divider()
    st.caption("Model: Gradient Boosting (CV-Tuned)\nROC-AUC 0.661 · PR-AUC 0.342 · Brier 0.127")

# ---------------------------------------------------------------------------
# Real-Time Inference & Route Metrics
# ---------------------------------------------------------------------------
X_input = build_feature_frame(
    selected_route,
    selected_carrier,
    selected_aircraft,
    selected_date,
    selected_hour,
    selected_condition,
    precip,
    visibility,
    wind,
    meta["route_meta"],
)
delay_prob = float(model.predict_proba(X_input)[0, 1])
risk_label, risk_color, pill_bg, advice = risk_classification(delay_prob, meta["risk_bands"])
opt_thr = meta["optimal_threshold"]
alert_flag = "DELAY ALERT (>30m)" if delay_prob >= opt_thr else "ON-TIME LIKELY"
hour_seen = selected_hour in route_carrier_hours[selected_route][selected_carrier]
is_monsoon = selected_date.month in [6, 7, 8, 9]
season_tag = "Monsoon Season" if is_monsoon else "Non-Monsoon"

route_all = df_all[df_all["route"] == selected_route]
route_op = op_all[op_all["route"] == selected_route]
total_sched = len(route_all)
cancelled_n = int(route_all["cancelled"].sum())
ontime_pct = (1.0 - route_op["is_delayed"].mean()) * 100.0
avg_delay = route_op["delay_min"].mean()
ontime_delta = ontime_pct - network_ontime

# Compute safer alternatives on the selected route
alt_rows = []
for c_alt in carriers:
    ac_alt = meta["route_carrier_aircraft"][selected_route][c_alt][0]
    for h_alt in route_carrier_hours[selected_route][c_alt]:
        alt_rows.append(
            {
                "Carrier": c_alt,
                "Aircraft": ac_alt,
                "Hour": h_alt,
                "Scheduled": f"{h_alt:02d}:00 IST",
                "_df": build_feature_frame(
                    selected_route,
                    c_alt,
                    ac_alt,
                    selected_date,
                    h_alt,
                    selected_condition,
                    precip,
                    visibility,
                    wind,
                    meta["route_meta"],
                ),
            }
        )

alt_X = pd.concat([r["_df"] for r in alt_rows], ignore_index=True)
alt_probs = model.predict_proba(alt_X)[:, 1]
alt_df = pd.DataFrame(
    [
        {
            "Carrier": r["Carrier"],
            "Slot": r["Scheduled"],
            "Aircraft": r["Aircraft"],
            "Delay Risk": float(p),
            "Risk Band": risk_classification(float(p), meta["risk_bands"])[0],
        }
        for r, p in zip(alt_rows, alt_probs)
    ]
).sort_values("Delay Risk")
best_alt = alt_df.iloc[0]
risk_saving_pp = (delay_prob - best_alt["Delay Risk"]) * 100

# ---------------------------------------------------------------------------
# Executive Top Banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="dash-banner">
        <div>
            <div class="dash-title">✈️ Flight Delay Risk Intelligence Dashboard</div>
            <div class="dash-subtitle">
                {rm['origin_city']} ({rm['origin']}) → {rm['destination_city']} ({rm['destination']}) ·
                {int(rm['flight_distance_km'])} km · {selected_carrier} ({selected_aircraft})
            </div>
        </div>
        <div class="dash-badges">
            <span class="dash-pill dash-pill-live">● REAL-TIME MODEL</span>
            <span class="dash-pill">📅 {selected_date.strftime('%d %b %Y')} · {selected_hour:02d}:00 IST</span>
            <span class="dash-pill">🌦️ {selected_condition} · {season_tag}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Scenario Toolbar (Compact Dashboard Control Strip)
p1, p2, p3, p4, p5 = st.columns([1, 1, 1, 1, 1.35])
with p1:
    st.button("☀️ Morning Clear", width="stretch", on_click=apply_preset, args=("BLR - MAA", date(2025, 2, 15), 8, "Clear"))
with p2:
    st.button("🌆 Evening Peak", width="stretch", on_click=apply_preset, args=("DEL - BLR", date(2025, 4, 18), 17, "Cloudy"))
with p3:
    st.button("🌧️ Monsoon Rain", width="stretch", on_click=apply_preset, args=("DEL - CCU", date(2025, 7, 18), 17, "Rain"))
with p4:
    st.button("⛈️ Severe Storm", width="stretch", on_click=apply_preset, args=("DEL - CCU", date(2025, 7, 21), 17, "Thunderstorm"))
with p5:
    st.button("📡 Live Airport Weather", type="primary", width="stretch", on_click=apply_live_weather)

if st.session_state["live_weather_note"]:
    st.toast(st.session_state["live_weather_note"], icon="📡")

# ---------------------------------------------------------------------------
# Dashboard KPI Strip (4 Equal Cards)
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {risk_color};">
            <div class="kpi-label">Predicted Delay Risk (&gt;30m)</div>
            <div class="kpi-value" style="color:{risk_color};">
                {delay_prob * 100:.1f}%
                <span class="risk-badge" style="background:{pill_bg}; color:{risk_color};">{risk_label}</span>
            </div>
            <div class="kpi-sub">{alert_flag} · Cutoff {opt_thr:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    delta_color = "#059669" if ontime_delta >= 0 else "#dc2626"
    delta_sign = "+" if ontime_delta >= 0 else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid #0f766e;">
            <div class="kpi-label">Route On-Time Rate (≤30m)</div>
            <div class="kpi-value">{ontime_pct:.1f}%</div>
            <div class="kpi-sub" style="color:{delta_color}; font-weight:600;">
                {delta_sign}{ontime_delta:.1f} pts vs network ({network_ontime:.1f}%)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid #0284c7;">
            <div class="kpi-label">Route Delay & Volume (2025)</div>
            <div class="kpi-value">{avg_delay:.1f} min</div>
            <div class="kpi-sub">{total_sched:,} scheduled · {cancelled_n:,} cancelled</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    save_txt = (
        f"Saves {risk_saving_pp:.1f} pts risk"
        if risk_saving_pp > 0.5
        else "Current selection is optimal"
    )
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid #7c3aed;">
            <div class="kpi-label">Safest Route Option</div>
            <div class="kpi-value" style="font-size:1.35rem; padding-top:0.2rem;">{best_alt['Carrier']} · {best_alt['Slot']}</div>
            <div class="kpi-sub"><b>{best_alt['Delay Risk']:.1%}</b> risk · {save_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

tab_dash, tab_model, tab_legacy = st.tabs(
    ["📊 Operations & Risk Dashboard", "🧪 Model Benchmarks & Drivers", "🌐 Static HTML (dashboard.html)"]
)

with tab_dash:
    # -----------------------------------------------------------------------
    # Row 1: Risk Gauge & Live Risk Factor Breakdown | Hourly & Carrier Charts
    # -----------------------------------------------------------------------
    left_panel, right_panel = st.columns([1.05, 1.45], gap="medium")

    with left_panel:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">LIVE RISK ASSESSMENT</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Delay Probability Gauge & Live Drivers</div>', unsafe_allow_html=True)

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=delay_prob * 100,
                    number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": "#102a2d"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
                        "bar": {"color": risk_color, "thickness": 0.72},
                        "bgcolor": "rgba(0,0,0,0)",
                        "steps": [
                            {"range": [0, 20], "color": "#d1fae5"},
                            {"range": [20, 40], "color": "#fef3c7"},
                            {"range": [40, 100], "color": "#fee2e2"},
                        ],
                        "threshold": {
                            "line": {"color": "#111827", "width": 3},
                            "thickness": 0.8,
                            "value": opt_thr * 100,
                        },
                    },
                )
            )
            gauge.update_layout(
                height=215,
                margin=dict(l=18, r=18, t=14, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(gauge, width="stretch")

            # Live contextual driver meters (visualizing why risk is high/low)
            vis_stress = min(100, max(5, int((15.0 - visibility) / 14.5 * 100)))
            rain_stress = min(100, max(4, int(precip / 25.0 * 100)))
            hour_stress = min(100, max(12, int((1 - np.cos((selected_hour - 6) * np.pi / 12)) * 45 + 10)))
            monsoon_stress = 82 if is_monsoon else 28

            st.markdown(
                f"""
                <div style="padding: 0.2rem 0.25rem 0.35rem 0.25rem;">
                    <div class="factor-row">
                        <div class="factor-head"><span>👁️ Visibility Impact ({visibility:.1f} km)</span><span>{vis_stress}%</span></div>
                        <div class="factor-track"><div class="factor-fill" style="width:{vis_stress}%; background:#0f766e;"></div></div>
                    </div>
                    <div class="factor-row">
                        <div class="factor-head"><span>🌧️ Precipitation Intensity ({precip:.1f} mm)</span><span>{rain_stress}%</span></div>
                        <div class="factor-track"><div class="factor-fill" style="width:{rain_stress}%; background:#0284c7;"></div></div>
                    </div>
                    <div class="factor-row">
                        <div class="factor-head"><span>🕒 Departure Hour Congestion ({selected_hour:02d}:00)</span><span>{hour_stress}%</span></div>
                        <div class="factor-track"><div class="factor-fill" style="width:{hour_stress}%; background:#d97706;"></div></div>
                    </div>
                    <div class="factor-row">
                        <div class="factor-head"><span>🌀 Seasonal Regime ({season_tag})</span><span>{monsoon_stress}%</span></div>
                        <div class="factor-track"><div class="factor-fill" style="width:{monsoon_stress}%; background:#7c3aed;"></div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"💡 **Advisory**: {advice}")
            if not hour_seen:
                seen_list = ", ".join(f"{h:02d}:00" for h in route_carrier_hours[selected_route][selected_carrier])
                st.warning(
                    f"Unseen schedule slot: **{selected_carrier}** operated on **{selected_route}** only at {seen_list} in 2025."
                )

    with right_panel:
        c_top_a, c_top_b = st.columns(2, gap="medium")

        with c_top_a:
            with st.container(border=True):
                st.markdown('<div class="section-kicker">HOURLY PROFILE</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="section-title">Delay % by Hour ({selected_route})</div>', unsafe_allow_html=True)
                hr_df = (
                    route_op.groupby("hour")
                    .agg(delay_pct=("is_delayed", lambda s: s.mean() * 100), flights=("is_delayed", "size"))
                    .reset_index()
                )
                hr_df["HourLabel"] = hr_df["hour"].map(lambda h: f"{h:02d}:00")
                hr_df["Selection"] = np.where(hr_df["hour"] == selected_hour, "Selected", "Other")
                fig_hr = px.bar(
                    hr_df,
                    x="HourLabel",
                    y="delay_pct",
                    color="Selection",
                    color_discrete_map={"Selected": "#dc2626", "Other": "#0f766e"},
                    text=hr_df["delay_pct"].map(lambda v: f"{v:.1f}%"),
                    hover_data={"flights": True, "delay_pct": ":.1f", "Selection": False},
                    labels={"HourLabel": "Departure Hour", "delay_pct": "Delayed >30m (%)"},
                )
                fig_hr.add_hline(y=20, line_dash="dot", line_color="#d97706", annotation_text="20% Med")
                fig_hr.update_traces(textposition="outside")
                fig_hr.update_layout(
                    height=330,
                    margin=dict(l=10, r=10, t=12, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(range=[0, max(34, hr_df["delay_pct"].max() * 1.25)], gridcolor="#edf2ef"),
                    showlegend=False,
                )
                st.plotly_chart(fig_hr, width="stretch")

        with c_top_b:
            with st.container(border=True):
                st.markdown('<div class="section-kicker">CARRIER BENCHMARK</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="section-title">Punctuality ({selected_route})</div>', unsafe_allow_html=True)
                car_df = (
                    route_op.groupby("carrier")
                    .agg(
                        ontime_pct=("is_delayed", lambda s: (1 - s.mean()) * 100),
                        avg_delay=("delay_min", "mean"),
                        flights=("is_delayed", "size"),
                    )
                    .reset_index()
                    .sort_values("ontime_pct", ascending=True)
                )
                fig_car = px.bar(
                    car_df,
                    y="carrier",
                    x="ontime_pct",
                    orientation="h",
                    color="avg_delay",
                    color_continuous_scale=["#0f766e", "#f59e0b", "#dc2626"],
                    text=car_df.apply(lambda r: f"{r['ontime_pct']:.1f}% ({r['avg_delay']:.1f}m)", axis=1),
                    hover_data={"flights": True, "ontime_pct": ":.1f", "avg_delay": ":.1f"},
                    labels={"carrier": "", "ontime_pct": "On-Time Rate (%)", "avg_delay": "Avg Delay"},
                )
                fig_car.update_traces(textposition="inside", insidetextanchor="middle", textfont=dict(color="white", size=12))
                fig_car.update_layout(
                    height=330,
                    margin=dict(l=8, r=10, t=12, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(range=[0, 102], gridcolor="#edf2ef"),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig_car, width="stretch")

        # Bottom-right card inside right_panel: Smart Alternative Matrix
        with st.container(border=True):
            st.markdown('<div class="section-kicker">DECISION OPTIMIZER</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="section-title">Alternative Slots & Carriers for {selected_route} ({selected_date.strftime("%d %b")})</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                alt_df,
                column_config={
                    "Delay Risk": st.column_config.ProgressColumn(
                        "Delay Risk (>30m)",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=1.0,
                    ),
                },
                width="stretch",
                hide_index=True,
            )

    # -----------------------------------------------------------------------
    # Row 2: Full-Width Monsoon Heatmap + Top Delayed/Reliable Routes
    # -----------------------------------------------------------------------
    b_left, b_right = st.columns([1.45, 1.0], gap="medium")

    with b_left:
        with st.container(border=True):
            h1, h2 = st.columns([1.2, 1.0])
            with h1:
                st.markdown('<div class="section-kicker">SEASONALITY MATRIX</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-title">Month × Weekday Delay Heatmap (Monsoon Effect)</div>', unsafe_allow_html=True)
            with h2:
                scope = st.radio(
                    "Scope",
                    ["All Routes", f"{selected_route} Only"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
            heat_src = op_all if scope == "All Routes" else route_op
            month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            heat_tbl = (
                heat_src.groupby(["month", "weekday"])["is_delayed"]
                .mean()
                .mul(100)
                .unstack()
                .reindex(index=range(1, 13), columns=range(7))
            )
            heat_tbl.index = month_names
            heat_tbl.columns = day_names

            fig_heat = px.imshow(
                heat_tbl,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale="YlOrRd",
                labels=dict(x="", y="", color="Delay %"),
            )
            fig_heat.update_layout(
                height=370,
                margin=dict(l=10, r=10, t=8, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_heat, width="stretch")

    with b_right:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">NETWORK LEADERBOARD</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Highest vs. Lowest Delay Routes (2025)</div>', unsafe_allow_html=True)
            rt_df = (
                op_all.groupby("route")
                .agg(delay_pct=("is_delayed", lambda s: s.mean() * 100), avg_delay=("delay_min", "mean"))
                .reset_index()
                .sort_values("delay_pct", ascending=False)
            )
            top_bottom = pd.concat([rt_df.head(5), rt_df.tail(5)]).sort_values("delay_pct", ascending=True)
            top_bottom["Highlight"] = np.where(
                top_bottom["route"] == selected_route,
                "Selected Route",
                np.where(top_bottom["delay_pct"] >= 18.0, "High Delay", "Reliable"),
            )
            fig_rt = px.bar(
                top_bottom,
                y="route",
                x="delay_pct",
                orientation="h",
                color="Highlight",
                color_discrete_map={"Selected Route": "#7c3aed", "High Delay": "#dc2626", "Reliable": "#0f766e"},
                text=top_bottom["delay_pct"].map(lambda v: f"{v:.1f}%"),
                hover_data={"avg_delay": ":.1f"},
                labels={"route": "", "delay_pct": "Delayed >30m (%)"},
            )
            fig_rt.update_traces(textposition="outside")
            fig_rt.update_layout(
                height=370,
                margin=dict(l=10, r=15, t=8, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(range=[0, top_bottom["delay_pct"].max() * 1.22], gridcolor="#edf2ef"),
                legend_title_text="",
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
            )
            st.plotly_chart(fig_rt, width="stretch")

with tab_model:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">MODEL EVALUATION</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Held-Out Test Set Benchmarks (n = 3,476 Operated Flights)</div>', unsafe_allow_html=True)
        metrics_df = pd.DataFrame(meta["test_metrics"])
        st.dataframe(
            metrics_df.style.format(
                {
                    "Threshold": "{:.3f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "ROC-AUC": "{:.4f}",
                    "PR-AUC": "{:.4f}",
                    "Brier Score": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        comp_df = metrics_df[
            metrics_df["Model"].isin(
                [
                    "Naive Baseline (Majority Class)",
                    "Logistic Regression (Baseline)",
                    "Logistic Regression (Tuned Thr)",
                    "Random Forest (Balanced)",
                    "Gradient Boosting (Tuned, thr=0.50)",
                    "Gradient Boosting (Tuned, Optimal Thr)",
                ]
            )
        ].melt(id_vars="Model", value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"], var_name="Metric", value_name="Score")
        fig_comp = px.bar(
            comp_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Baseline vs. Gradient Boosting Comparison",
        )
        fig_comp.update_layout(
            height=380,
            yaxis=dict(range=[0, 0.8], gridcolor="#edf2ef"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_comp, width="stretch")

with tab_legacy:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">COURSEWORK ARTIFACT</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Static Offline HTML Dashboard (dashboard.html)</div>', unsafe_allow_html=True)
        st.markdown(
            "This dashboard upgrades the earlier offline `02_Python_notebook/dashboard.html` into a reactive, "
            "cloud-deployed analytics interface powered by the CV-tuned `GradientBoostingClassifier` (`ROC-AUC 0.6609`, "
            "`PR-AUC 0.3422`, `Brier 0.1268`, cutoff `0.185`). You can still download or preview the static HTML below."
        )
        if LEGACY_HTML_PATH.is_file():
            html_bytes = LEGACY_HTML_PATH.read_bytes()
            st.download_button(
                "⬇️ Download Static dashboard.html",
                data=html_bytes,
                file_name="dashboard.html",
                mime="text/html",
            )
            with st.expander("Preview embedded static dashboard.html", expanded=False):
                html_str = html_bytes.decode("utf-8")
                if hasattr(st, "iframe"):
                    st.iframe(html_str, height=720)
                else:
                    st.components.v1.html(html_str, height=720, scrolling=True)
        else:
            st.info("Static `dashboard.html` was not found in `../02_Python_notebook/dashboard.html`.")
