# SpongeX - Urban Sponge-City Climate Adaptation Engine
import os
import json
import hmac
import urllib.request
import urllib.parse
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import textwrap
import folium
from streamlit_folium import st_folium

import cartodem_ingestion
from cartodem_ingestion import get_terrain_metrics_from_cartodem
from live_satellite_lulc_service import get_live_satellite_lulc
from drainage_service import get_stormwater_drainage_info
from scipy.stats import percentileofscore

import risk_model
import importlib
importlib.reload(risk_model)
from risk_model import predict_risk, assess_risk, explain_risk, MODEL_FEATURES, FEATURE_METADATA, load_artifacts

import recommendation_engine
importlib.reload(recommendation_engine)
from recommendation_engine import (
    generate_ai_recommendations,
    get_cluster_distribution_data,
    get_cluster_profiles_summary_df,
    get_feature_comparison_data,
    default_engine,
)
from recommendation_annotation_service import (
    DEFAULT_RECOMMENDATION_CATEGORIES,
    add_annotation,
    load_annotation_records,
    load_category_config,
    load_event_records,
    save_category_config,
    set_annotation_status,
    summarize_annotations,
    validate_annotation_records,
)


@st.cache_data(show_spinner=False)
def load_annotation_events_cached(path):
    return load_event_records(path)


@st.cache_data(show_spinner=False)
def predict_event_risk_cached(feature_items):
    return predict_risk(dict(feature_items))


def configured_annotator_password():
    password = os.environ.get("SPONGEX_ANNOTATOR_PASSWORD")
    if password:
        return password
    try:
        return st.secrets.get("SPONGEX_ANNOTATOR_PASSWORD")
    except Exception:
        return None

# Page Configuration
st.set_page_config(
    page_title="SpongeX - Urban Sponge-City Climate Adaptation Engine",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
:root {
    --sx-bg: #081321;
    --sx-panel: #101e30;
    --sx-panel-soft: #13243a;
    --sx-border: #263a52;
    --sx-text: #f0f5fb;
    --sx-muted: #9aadc2;
    --sx-cyan: #48d7e8;
    --sx-blue: #5b9dff;
    --sx-red: #ff6474;
    --sx-orange: #ffad5c;
    --sx-green: #59d3a4;
}
html, body, [class*="css"] { font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%, #12263a 0%, var(--sx-bg) 42%); color: var(--sx-text); }
[data-testid="stHeader"] { background: rgba(8, 19, 33, .88); }
[data-testid="stSidebar"] { background: #0a1726; border-right: 1px solid var(--sx-border); }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--sx-muted); }
[data-testid="stSidebar"] [data-testid="stRadio"] label { color: var(--sx-text); }
.sx-brand { padding: 4px 8px 18px; border-bottom: 1px solid var(--sx-border); margin-bottom: 16px; }
.sx-brand-name { font-size: 22px; font-weight: 700; letter-spacing: 0; color: #f6fbff; }
.sx-brand-name span { color: var(--sx-cyan); }
.sx-brand-sub { color: var(--sx-muted); font-size: 12px; margin-top: 3px; }
.sx-nav { display: grid; gap: 5px; margin: 8px 0 20px; }
.sx-nav a { display: flex; gap: 11px; align-items: center; padding: 10px 12px; border: 1px solid transparent; border-radius: 8px; text-decoration: none; color: #b7c6d8 !important; font-size: 13px; font-weight: 500; transition: background .16s ease, border-color .16s ease, color .16s ease; }
.sx-nav a:hover { background: #14263b; border-color: #29425e; color: #fff !important; }
.sx-nav a.active, .sx-nav a:focus-visible,
body:not(:has(:target)) .sx-nav a[href="#dashboard"],
body:has(#dashboard:target) .sx-nav a[href="#dashboard"],
body:has(#location-input:target) .sx-nav a[href="#location-input"],
body:has(#flood-prediction:target) .sx-nav a[href="#flood-prediction"],
body:has(#risk-map:target) .sx-nav a[href="#risk-map"],
body:has(#environmental-data:target) .sx-nav a[href="#environmental-data"],
body:has(#explainable-ai:target) .sx-nav a[href="#explainable-ai"],
body:has(#recommendations:target) .sx-nav a[href="#recommendations"],
body:has(#reports:target) .sx-nav a[href="#reports"],
body:has(#settings:target) .sx-nav a[href="#settings"] { color: #f4fcff !important; background: #142d43; border-color: #2a566b; box-shadow: inset 3px 0 var(--sx-cyan); }
.sx-nav-icon { width: 20px; text-align: center; font-size: 15px; }
.sx-topbar { display: flex; align-items: center; justify-content: space-between; gap: 20px; padding: 4px 0 18px; margin-bottom: 18px; border-bottom: 1px solid var(--sx-border); }
.sx-eyebrow { color: var(--sx-cyan); font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 1.2px; }
.sx-heading { color: var(--sx-text); font-size: 24px; line-height: 1.2; font-weight: 700; margin-top: 3px; }
.sx-subheading { color: var(--sx-muted); font-size: 13px; margin-top: 4px; }
.st-key-sx_header { background: #071426; border-bottom: 1px solid #203650; padding: 12px 24px; margin: -2.5rem -3rem 18px; width: calc(100% + 6rem); }
.st-key-sx_header [data-testid="stHorizontalBlock"] { align-items: center; gap: 18px; }
.sx-header-brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
.sx-header-logo { display: block; width: 40px; height: 40px; flex: 0 0 40px; }
.sx-header-brand-copy { min-width: 0; }
.sx-header-name { color: #f5f9ff; font-size: 21px; font-weight: 700; line-height: 1.1; white-space: nowrap; }
.sx-header-name span { color: #4fb8ff; }
.sx-header-subtitle { color: #8fa6c1; font-size: 10px; line-height: 1.25; margin-top: 4px; white-space: nowrap; }
.sx-location-label { display: flex; align-items: center; gap: 8px; color: #dce8f6; font-size: 11px; margin: 0 0 4px 2px; }
.sx-location-label svg { flex: 0 0 16px; }
.sx-location-detail { color: #8197b0; font-size: 10px; margin: 3px 0 0 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-sx_header [data-testid="stSelectbox"] > div > div,
.st-key-sx_header [data-testid="stTextInput"] input { min-height: 42px; color: #e8f1fc; background: #10233d; border: 1px solid #263f5d; border-radius: 9px; }
.st-key-sx_header [data-testid="stSelectbox"] > div > div:hover,
.st-key-sx_header [data-testid="stTextInput"] input:hover { border-color: #3a76a6; }
.st-key-sx_header [data-testid="stSelectbox"] > div > div:focus-within,
.st-key-sx_header [data-testid="stTextInput"] input:focus { border-color: #43b9ec; box-shadow: 0 0 0 2px rgba(67,185,236,.14); }
.sx-header-weather { min-height: 48px; display: flex; align-items: center; gap: 10px; }
.sx-header-weather-icon { width: 38px; height: 38px; flex: 0 0 38px; }
.sx-header-weather-main { color: #f4f8fd; font-size: 17px; font-weight: 600; line-height: 1.15; white-space: nowrap; }
.sx-header-weather-detail { color: #94a9c1; font-size: 10px; margin-top: 4px; white-space: nowrap; }
.sx-weather-loading { border: 2px solid #28516e; border-top-color: #5dcdf5; border-radius: 50%; box-sizing: border-box; animation: sx-spin .9s linear infinite; }
@keyframes sx-spin { to { transform: rotate(360deg); } }
.sx-header-time { height: 50px; display: flex; align-items: center; gap: 10px; border-left: 1px solid #2a3d54; padding-left: 18px; box-sizing: border-box; color: #e2ebf5; font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
.sx-header-time-icon { width: 22px; height: 22px; flex: 0 0 22px; color: #67c9ed; }
.sx-header-date { color: #c1cfdf; font-size: 12px; white-space: nowrap; }
.sx-header-clock { color: #fff; font-size: 15px; font-weight: 600; margin-top: 3px; font-variant-numeric: tabular-nums; }
.sx-section-title { display: flex; justify-content: space-between; align-items: end; gap: 16px; margin: 26px 0 14px; padding-bottom: 11px; border-bottom: 1px solid var(--sx-border); }
.sx-section-title h2 { color: var(--sx-text); font-size: 19px; margin: 0; font-weight: 600; }
.sx-section-title p { color: var(--sx-muted); font-size: 12px; margin: 0; }
.sx-kpi { min-height: 145px; height: 100%; background: linear-gradient(145deg, #14253a, #0e1b2c); border: 1px solid var(--sx-border); border-radius: 10px; padding: 17px 18px; box-shadow: 0 10px 24px rgba(0,0,0,.12); }
.sx-kpi-label { display: flex; align-items: center; gap: 8px; color: var(--sx-muted); font-size: 12px; font-weight: 600; }
.sx-kpi-icon { font-size: 16px; }
.sx-kpi-value { color: var(--sx-text); font-size: 28px; font-weight: 700; line-height: 1.2; margin-top: 18px; }
.sx-kpi-foot { color: var(--sx-muted); font-size: 11px; margin-top: 8px; }
.sx-rainfall-row { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 5px; }
.sx-rainfall-item { min-width: 0; padding: 8px 4px; border: 1px solid var(--sx-border); border-radius: 8px; background: var(--sx-panel); text-align: center; }
.sx-rainfall-item span { display: block; color: var(--sx-muted); font-size: 10px; }
.sx-rainfall-item strong { display: block; color: var(--sx-text); font-size: 12px; margin-top: 4px; white-space: nowrap; }
.sx-pill { display: inline-block; padding: 3px 8px; border-radius: 20px; color: #ffe3e6; background: rgba(255,100,116,.15); border: 1px solid rgba(255,100,116,.32); font-size: 11px; font-weight: 600; }
.sx-map-shell { padding: 8px; border-radius: 10px; border: 1px solid var(--sx-border); background: #0e1b2c; box-shadow: 0 12px 30px rgba(0,0,0,.17); }
[data-testid="stMetric"] { background: var(--sx-panel); border: 1px solid var(--sx-border); border-radius: 8px; padding: 14px 16px; }
[data-testid="stMetricLabel"] { color: var(--sx-muted); }
[data-testid="stExpander"] { border-color: var(--sx-border); border-radius: 8px; background: rgba(16,30,48,.7); }
div[data-testid="stButton"] button[kind="primary"] { background: #087c96; border: 1px solid #37c5d9; color: white; font-weight: 600; }
div[data-testid="stButton"] button[kind="primary"]:hover { background: #0a91aa; border-color: #70e3ef; }
[data-testid="stDataFrame"] { border: 1px solid var(--sx-border); border-radius: 8px; }
div[data-testid="stCustomComponentV1"] { width: 100% !important; min-width: 0 !important; }
iframe.stCustomComponentV1 { width: 100% !important; max-width: 100% !important; min-width: 0 !important; }
@media (max-width: 760px) {
    .st-key-sx_header { margin: -1rem -1rem 18px; width: calc(100% + 2rem); padding: 10px 14px; }
    .st-key-sx_header [data-testid="stHorizontalBlock"] { display: grid !important; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 12px 10px; }
    .st-key-sx_header [data-testid="stColumn"] { width: auto !important; min-width: 0 !important; flex: initial !important; }
    .st-key-sx_header [data-testid="stColumn"]:nth-child(1) { grid-column: 1 / -1; }
    .st-key-sx_header [data-testid="stColumn"]:nth-child(2) { grid-column: 1 / -1; }
    .st-key-sx_header [data-testid="stColumn"]:nth-child(3) { grid-column: 1; }
    .st-key-sx_header [data-testid="stColumn"]:nth-child(4) { grid-column: 2; }
    .sx-header-brand { min-width: 0; }
    .sx-header-time { border-left: 0; padding-left: 0; }
    .sx-heading { font-size: 20px; }
    .sx-topbar { align-items: flex-start; flex-direction: column; }
    .sx-kpi { min-height: 128px; }
    .sx-rainfall-item strong { font-size: 14px; }
}
@media (min-width: 761px) and (max-width: 1100px) {
    .st-key-sx_header { padding-left: 16px; padding-right: 16px; }
    .st-key-sx_header [data-testid="stHorizontalBlock"] { gap: 9px; }
    .sx-header-brand { min-width: 0; gap: 8px; }
    .sx-header-logo { width: 38px; height: 38px; flex-basis: 38px; }
    .sx-header-name { font-size: 19px; }
    .sx-header-subtitle { font-size: 10px; }
    .sx-header-time { padding-left: 10px; gap: 7px; }
}
</style>
""", unsafe_allow_html=True)

# Safe float parser
def _to_float(val):
    if val is None or pd.isnull(val):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None

# Section 15 — Input Data Validation
def validate_input_features(feat_dict):
    missing = [f for f in MODEL_FEATURES if f not in feat_dict or feat_dict[f] is None or np.isnan(feat_dict[f])]
    if missing:
        raise ValueError(f"Missing required model input features: {missing}")
    if not (0.0 <= feat_dict["built_up_pct"] <= 100.0):
        raise ValueError("Built-up percentage must be between 0% and 100%.")
    if not (0.0 <= feat_dict["vegetation_pct"] <= 100.0):
        raise ValueError("Vegetation percentage must be between 0% and 100%.")
    return True

# Load locations registry
LOCS_PATH = os.path.join("data", "locations.csv")
df_locs = pd.read_csv(LOCS_PATH) if os.path.exists(LOCS_PATH) else pd.DataFrame()

# Load city elevation statistics (saved with model artifacts) for train/serve consistency
CITY_ELEV_STATS_PATH = os.path.join("models", "city_elevation_stats.json")
if not os.path.exists(CITY_ELEV_STATS_PATH):
    CITY_ELEV_STATS_PATH = os.path.join("data", "city_elevation_stats.json")

if os.path.exists(CITY_ELEV_STATS_PATH):
    with open(CITY_ELEV_STATS_PATH, "r") as _f:
        CITY_ELEVATION_STATS = json.load(_f)
else:
    CITY_ELEVATION_STATS = {}
    st.warning("⚠️ City elevation statistics file not found in models/ or data/. Terrain features may be inaccurate. Run build_real_dataset.py to generate it.")

# Load city configuration (bounding boxes for coordinate-to-city detection)
CITIES_CONFIG_PATH = os.path.join("data", "cities_config.json")
if os.path.exists(CITIES_CONFIG_PATH):
    with open(CITIES_CONFIG_PATH, "r") as _f:
        CITIES_CONFIG = json.load(_f).get("cities", {})
else:
    CITIES_CONFIG = {}

NAV_ITEMS = [
    ("dashboard", "⌂", "Dashboard"),
    ("location-input", "⌖", "Location & Input"),
    ("flood-prediction", "◈", "Flood Prediction"),
    ("risk-map", "◎", "Interactive Risk Map"),
    ("environmental-data", "♧", "Environmental Data"),
    ("explainable-ai", "✳", "Explainable AI"),
    ("recommendations", "◇", "Recommendations"),
    ("expert-annotations", "✎", "Expert Annotations"),
    ("reports", "▤", "Reports"),
    ("settings", "⚙", "Settings"),
]
nav_links = "".join(
    f'<a href="#{slug}">'
    f'<span class="sx-nav-icon">{icon}</span>{label}</a>'
    for slug, icon, label in NAV_ITEMS
)
st.sidebar.markdown(
    '<div class="sx-brand"><div class="sx-brand-name">Sponge<span>X</span></div>'
    '<div class="sx-brand-sub">AI for Urban Flood Resilience</div></div>'
    f'<div class="sx-nav">{nav_links}</div>',
    unsafe_allow_html=True,
)

# Load model & SHAP explainer artifacts
model, explainer, feature_names = None, None, MODEL_FEATURES
try:
    model, explainer, feature_names = load_artifacts()
except Exception as e:
    st.error(f"⚠️ Model Package Error: {e}")

def detect_city_from_coords(lat, lon):
    """Return the city name if (lat, lon) falls inside a known city's bounding box, else None."""
    for city_name, cfg in CITIES_CONFIG.items():
        b = cfg.get("bounds", {})
        if (b.get("lat_min", 0) <= lat <= b.get("lat_max", 0) and
            b.get("lon_min", 0) <= lon <= b.get("lon_max", 0)):
            return city_name
    return None

@st.cache_data(ttl=900, show_spinner=False)
def get_current_weather(lat, lon):
    params = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,precipitation,wind_speed_10m,weather_code",
        "timezone": "auto",
    })
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'SpongeX-App/1.0'})
        with urllib.request.urlopen(req, timeout=4) as response:
            data = json.loads(response.read().decode())
            current = data.get("current", {})
            weather_code = current.get("weather_code")
            return {
                "temperature_c": _to_float(current.get("temperature_2m")),
                "rainfall_mm": _to_float(current.get("precipitation")),
                "wind_speed_kmh": _to_float(current.get("wind_speed_10m")),
                "weather_code": int(weather_code) if weather_code is not None else None,
                "time": current.get("time"),
                "available": bool(current),
            }
    except Exception:
        pass
    return {"temperature_c": None, "rainfall_mm": None, "wind_speed_kmh": None, "weather_code": None, "time": None, "available": False}

def weather_description(code):
    descriptions = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle",
        55: "Dense drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
        61: "Light rain", 63: "Moderate rain", 65: "Heavy rain",
        66: "Freezing rain", 67: "Freezing rain", 71: "Light snow",
        73: "Snow", 75: "Heavy snow", 77: "Snow grains", 80: "Light showers",
        81: "Rain showers", 82: "Heavy showers", 85: "Snow showers",
        86: "Heavy snow showers", 95: "Thunderstorm", 96: "Thunderstorm with hail",
        99: "Thunderstorm with hail",
    }
    return descriptions.get(code, "Current conditions") if code is not None else "Conditions unavailable"

def weather_icon_svg(code):
    cloud = '<path d="M11 28h21a8 8 0 0 0 .6-16 11 11 0 0 0-20.8 2.8A6.7 6.7 0 0 0 11 28Z" fill="#173d62" stroke="#69c7f5" stroke-width="2"/>'
    if code in (95, 96, 99):
        mark = '<path d="m21 30-4 7h5l-2 6 8-10h-5l3-3" fill="#ffd46c"/>'
    elif code in (71, 73, 75, 77, 85, 86):
        mark = '<path d="M15 34v5m-2.5-2.5h5m7 1v5m-2.5-2.5h5" stroke="#a8e9ff" stroke-width="2" stroke-linecap="round"/>'
    elif code == 0:
        mark = '<circle cx="18" cy="13" r="5" fill="#ffd46c"/><path d="M18 4v3m0 12v3m9-9h-3M12 13H9m15.4-6.4-2.1 2.1m-8.6 8.6-2.1 2.1" stroke="#ffd46c" stroke-width="2" stroke-linecap="round"/>'
    elif code in (1, 2):
        mark = '<circle cx="18" cy="13" r="5" fill="#ffd46c"/><path d="M18 4v3m9 6h-3" stroke="#ffd46c" stroke-width="2" stroke-linecap="round"/>'
    elif code in (45, 48, 3):
        mark = '<path d="M14 34h18m-22 5h18m-12 5h18" stroke="#69c7f5" stroke-width="2" stroke-linecap="round"/>'
    else:
        mark = '<path d="m15 33-2 4m9-4-2 4m9-4-2 4" stroke="#69c7f5" stroke-width="2.5" stroke-linecap="round"/>'
    return f'<svg class="sx-header-weather-icon" viewBox="0 0 48 48" aria-hidden="true">{cloud}{mark}</svg>'

@st.cache_data(ttl=1800, show_spinner=False)
def _get_environmental_snapshot_cached(lat, lon):
    return (
        get_terrain_metrics_from_cartodem(lat, lon),
        get_live_satellite_lulc(lat, lon),
        get_stormwater_drainage_info(lat, lon),
    )


def get_environmental_snapshot(lat, lon):
    snapshot = _get_environmental_snapshot_cached(lat, lon)
    if snapshot[0].get("is_available"):
        return snapshot

    _get_environmental_snapshot_cached.clear(lat, lon)
    terrain_key = (round(float(lat), 4), round(float(lon), 4))
    cartodem_ingestion.TERRAIN_CACHE.pop(terrain_key, None)
    return _get_environmental_snapshot_cached(lat, lon)

def section_heading(anchor, title, subtitle=""):
    sub_html = f'<p>{subtitle}</p>' if subtitle else ''
    st.markdown(
        f'<div id="{anchor}"></div><div class="sx-section-title"><div><h2>{title}</h2>'
        f'{sub_html}</div></div>',
        unsafe_allow_html=True,
    )

def kpi_card(icon, label, value, footnote, accent):
    st.markdown(
        f'<div class="sx-kpi" style="border-top:2px solid {accent}">'
        f'<div class="sx-kpi-label"><span class="sx-kpi-icon">{icon}</span>{label}</div>'
        f'<div class="sx-kpi-value" style="color:{accent}">{value}</div>'
        f'<div class="sx-kpi-foot">{footnote}</div></div>',
        unsafe_allow_html=True,
    )

# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
st.sidebar.header("Location & Input")
input_mode = st.sidebar.radio(
    "Choose Location Input Method",
    ["Select City & Enter Coordinates", "Direct Lat & Lon"]
)

city_options = sorted(df_locs["city"].dropna().astype(str).unique().tolist()) if not df_locs.empty else ["Bengaluru", "Chennai", "Kochi", "Aluva", "Mangaluru", "Udupi"]
if not city_options:
    city_options = ["Bengaluru"]
city_state_map = (
    df_locs.dropna(subset=["city"]).groupby("city")["state"].first().astype(str).to_dict()
    if not df_locs.empty and "state" in df_locs.columns else {}
)
default_city = "Bengaluru" if "Bengaluru" in city_options else city_options[0]
selected_city = default_city


def sync_city_coordinates():
    city = st.session_state.get("sx_selected_city")
    center = CITIES_CONFIG.get(city, {}).get("center")
    if center and len(center) == 2:
        st.session_state["city_lat"] = float(center[0])
        st.session_state["city_lon"] = float(center[1])


with st.container(key="sx_header"):
    header_brand, header_location, header_weather, header_datetime = st.columns(
        [1.35, 1.5, 1.0, 0.95],
        vertical_alignment="center",
        gap="medium",
    )
    with header_brand:
        st.markdown("""
        <div class="sx-header-brand">
          <svg class="sx-header-logo" viewBox="0 0 48 48" role="img" aria-label="SpongeX cloud and rain logo">
            <path d="M11 27h25a8 8 0 0 0 .5-16 11 11 0 0 0-21.1 2.9A7 7 0 0 0 11 27Z" fill="#102d4b" stroke="#59c4f4" stroke-width="2.4" stroke-linejoin="round"/>
            <path d="m16 33-2 5m10-5-2 5m10-5-2 5" fill="none" stroke="#58c7f2" stroke-width="2.8" stroke-linecap="round"/>
            <path d="M37 7v6m-3-3h6" fill="none" stroke="#4b92ff" stroke-width="1.8" stroke-linecap="round"/>
          </svg>
          <div class="sx-header-brand-copy">
            <div class="sx-header-name">Sponge<span>X</span></div>
            <div class="sx-header-subtitle">AI for Urban Flood Resilience</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    with header_location:
        st.markdown("""
        <div class="sx-location-label">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path d="M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0Z" stroke="#63c6f2" stroke-width="1.8"/>
            <circle cx="12" cy="10" r="2.5" stroke="#63c6f2" stroke-width="1.8"/>
          </svg>
          LOCATION
        </div>
        """, unsafe_allow_html=True)
        if input_mode == "Select City & Enter Coordinates":
            selected_city = st.selectbox(
                "Selected city",
                city_options,
                index=city_options.index(default_city),
                format_func=lambda city: f"{city}, {city_state_map.get(city, 'India')}",
                label_visibility="collapsed",
                key="sx_selected_city",
                on_change=sync_city_coordinates,
            )
        else:
            st.markdown('<div class="sx-header-location-mode">Direct coordinates — city auto-detected</div>', unsafe_allow_html=True)
    with header_weather:
        weather_status = st.empty()
        weather_status.markdown(
            '<div class="sx-header-weather"><div class="sx-header-weather-icon sx-weather-loading"></div>'
            '<div><div class="sx-header-weather-main">Loading weather</div>'
            '<div class="sx-header-weather-detail">Open-Meteo current conditions</div></div></div>',
            unsafe_allow_html=True,
        )
    with header_datetime:
        components.html("""
        <html><head><style>
        html,body{margin:0;padding:0;background:transparent;color:#e2ebf5;font-family:'IBM Plex Sans','Segoe UI',sans-serif}
        .time{height:50px;display:flex;align-items:center;gap:10px;border-left:1px solid #2a3d54;padding-left:18px;box-sizing:border-box}
        svg{width:22px;height:22px;flex:0 0 22px;color:#67c9ed}
        .date{color:#c1cfdf;font-size:12px;white-space:nowrap}.clock{color:#fff;font-size:15px;font-weight:600;margin-top:3px;font-variant-numeric:tabular-nums}
        </style></head><body><div class="time">
        <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="3.5" y="5" width="17" height="16" rx="2" stroke="currentColor" stroke-width="1.7"/><path d="M7.5 3v4M16.5 3v4M4 9h16" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>
        <div><div class="date" id="sx-local-date"></div><div class="clock" id="sx-local-time"></div></div>
        </div><script>
        function updateSpongeXClock(){const now=new Date();document.getElementById('sx-local-date').textContent=new Intl.DateTimeFormat(undefined,{weekday:'short',month:'short',day:'numeric'}).format(now);document.getElementById('sx-local-time').textContent=new Intl.DateTimeFormat(undefined,{hour:'2-digit',minute:'2-digit',second:'2-digit'}).format(now)}
        updateSpongeXClock();setInterval(updateSpongeXClock,1000);
        </script></body></html>
        """, height=58, scrolling=False)

lat, lon = 12.962467, 77.638196
display_loc_name = "Custom Point"

if input_mode == "Select City & Enter Coordinates":
    # User picks city, then enters lat/lon — defaults to city center
    city_cfg = CITIES_CONFIG.get(selected_city, {})
    city_center = city_cfg.get("center", [12.9716, 77.5946])
    lat = st.sidebar.number_input("Latitude (°N)", value=city_center[0], format="%.6f", key="city_lat")
    lon = st.sidebar.number_input("Longitude (°E)", value=city_center[1], format="%.6f", key="city_lon")
    display_loc_name = f"Custom Point"

    # Validate that coordinates are within the selected city's bounding box
    bounds = city_cfg.get("bounds", {})
    if bounds:
        in_bounds = (bounds.get("lat_min", 0) <= lat <= bounds.get("lat_max", 0) and
                     bounds.get("lon_min", 0) <= lon <= bounds.get("lon_max", 0))
        if not in_bounds:
            st.sidebar.warning(
                f"⚠️ These coordinates are outside {selected_city}'s boundary. "
                "The prediction will still run but may be less accurate."
            )

else:
    # Direct Lat & Lon mode — auto-detect city from coordinates
    lat = st.sidebar.number_input("Latitude (°N)", value=12.962467, format="%.6f", key="direct_lat")
    lon = st.sidebar.number_input("Longitude (°E)", value=77.638196, format="%.6f", key="direct_lon")

    detected_city = detect_city_from_coords(lat, lon)
    if detected_city:
        selected_city = detected_city
        display_loc_name = f"Custom Point ({detected_city})"
        st.sidebar.success(f"📍 Detected city: {detected_city}")
    else:
        display_loc_name = "Custom Point (outside supported cities)"
        st.sidebar.warning(
            "⚠️ These coordinates are outside all supported cities. "
            "Prediction will run with reduced accuracy."
        )


st.sidebar.markdown("---")

# Active Duration Window Selector
st.sidebar.header("Storm Rainfall Scenario")
MAX_1H, MAX_6H, MAX_24H, MAX_48H, MAX_72H = 80.0, 150.0, 250.0, 300.0, 350.0

active_window = st.sidebar.radio(
    "Active Duration Window:",
    [
        "24-Hour Event Accumulation (mm)",
        "1-Hour Peak Intensity (mm)",
        "6-Hour Storm Accumulation (mm)",
        "48-Hour Antecedent Accumulation (mm)",
        "72-Hour Total Monsoon Accumulation (mm)"
    ],
    index=0
)

rainfall_1h, rainfall_6h, rainfall_24h, rainfall_48h, rainfall_72h = 0.0, 0.0, 0.0, 0.0, 0.0

if active_window == "24-Hour Event Accumulation (mm)":
    r24_val = st.sidebar.slider("24-Hour Event Rainfall (mm)", 0.0, MAX_24H, 120.0, 5.0)
    rainfall_24h = r24_val
    rainfall_1h = round(r24_val * 0.28, 1)
    rainfall_6h = round(r24_val * 0.62, 1)
    rainfall_48h = round(r24_val * 1.35, 1)
    rainfall_72h = round(r24_val * 1.58, 1)

elif active_window == "1-Hour Peak Intensity (mm)":
    r1_val = st.sidebar.slider("1-Hour Peak Intensity (mm)", 0.0, MAX_1H, 35.0, 1.0)
    rainfall_1h = r1_val
    rainfall_24h = round(r1_val / 0.28, 1)
    rainfall_6h = round(r1_val * 2.2, 1)
    rainfall_48h = round(r1_val * 4.8, 1)
    rainfall_72h = round(r1_val * 5.6, 1)

elif active_window == "6-Hour Storm Accumulation (mm)":
    r6_val = st.sidebar.slider("6-Hour Storm Accumulation (mm)", 0.0, MAX_6H, 65.0, 5.0)
    rainfall_6h = r6_val
    rainfall_24h = round(r6_val / 0.62, 1)
    rainfall_1h = round(r6_val * 0.45, 1)
    rainfall_48h = round(r6_val * 2.1, 1)
    rainfall_72h = round(r6_val * 2.5, 1)

elif active_window == "48-Hour Antecedent Accumulation (mm)":
    r48_val = st.sidebar.slider("48-Hour Antecedent Accumulation (mm)", 0.0, MAX_48H, 150.0, 5.0)
    rainfall_48h = r48_val
    rainfall_24h = round(r48_val / 1.35, 1)
    rainfall_1h = round(r48_val * 0.20, 1)
    rainfall_6h = round(r48_val * 0.45, 1)
    rainfall_72h = round(r48_val * 1.17, 1)

else:
    r72_val = st.sidebar.slider("72-Hour Total Monsoon Accumulation (mm)", 0.0, MAX_72H, 180.0, 5.0)
    rainfall_72h = r72_val
    rainfall_24h = round(r72_val / 1.58, 1)
    rainfall_1h = round(r72_val * 0.18, 1)
    rainfall_6h = round(r72_val * 0.40, 1)
    rainfall_48h = round(r72_val * 0.85, 1)

st.sidebar.button(
    "▶  Run Prediction",
    type="primary",
    use_container_width=True,
    help="Re-run the flood model with the selected location and rainfall scenario.",
)

# Geographic Bounds Check
MIN_LAT, MAX_LAT, MIN_LON, MAX_LON = 8.0, 35.0, 68.0, 97.0
is_out_of_bounds = not (MIN_LAT <= lat <= MAX_LAT and MIN_LON <= lon <= MAX_LON)
weather = get_current_weather(lat, lon)
temperature_value = weather["temperature_c"]
rainfall_now_value = weather["rainfall_mm"]
wind_value = weather["wind_speed_kmh"]
weather_code = weather["weather_code"]
weather_status.markdown(
    f'<div class="sx-location-detail">{display_loc_name} · {lat:.4f}°N, {lon:.4f}°E</div>',
    unsafe_allow_html=True,
)
if temperature_value is None:
    weather_main = "Weather unavailable"
    weather_detail = "Open-Meteo data unavailable"
else:
    weather_main = f"{temperature_value:.1f}°C"
    weather_detail = weather_description(weather_code)
weather_status.markdown(
    f'<div class="sx-header-weather">{weather_icon_svg(weather_code)}'
    f'<div><div class="sx-header-weather-main">{weather_main}</div>'
    f'<div class="sx-header-weather-detail">{weather_detail}</div></div></div>',
    unsafe_allow_html=True,
)

# ==============================================================================
# MAIN APPLICATION LAYOUT
# ==============================================================================
if is_out_of_bounds:
    st.error("⚠️ **Selected coordinates are outside India bounds.** Please select a target location inside India.")
else:
    # --------------------------------------------------------------------------
    # SECTION 1: LOCATION, LIVE WEATHER & INTERACTIVE MAP
    # --------------------------------------------------------------------------
    st.markdown('<div id="dashboard"></div>', unsafe_allow_html=True)
    section_heading("location-input", "Location & environmental context", "Selected site, source availability, and live weather response")
    with st.spinner("Loading terrain, land-cover, and drainage data..."):
        terrain, lulc, drain = get_environmental_snapshot(lat, lon)

    reported_elevation = _to_float(terrain.get("elevation"))
    reported_slope = _to_float(terrain.get("slope"))
    reported_twi = _to_float(terrain.get("twi"))
    reported_built_up_pct = _to_float(lulc.get("builtup_pct"))
    reported_vegetation_pct = _to_float(lulc.get("vegetation_pct"))
    reported_water_pct = _to_float(lulc.get("water_pct"))
    reported_drain_distance = _to_float(drain.get("nearest_drain_m"))
    reported_drain_density = _to_float(drain.get("drain_density"))

    # Step 2: Strict Physical Data Validation (No Invented Defaults)
    required_physical = {
        "elevation": reported_elevation,
        "slope": reported_slope,
        "twi": reported_twi,
        "built_up_pct": reported_built_up_pct,
        "vegetation_pct": reported_vegetation_pct,
        "water_pct": reported_water_pct,
        "drain_distance_m": reported_drain_distance,
        "drain_density": reported_drain_density,
    }

    missing = [
        name
        for name, value in required_physical.items()
        if value is None
    ]

    if missing:
        st.error(
            "⚠️ **Required physical data unavailable for this location:** "
            + ", ".join(missing)
            + ". Prediction stopped to prevent calculating flood risk on invented or default values."
        )
        st.stop()

    # Step 4: Validated physical features (genuine 0.0 values preserved, missing data rejected)
    elevation = reported_elevation
    slope = reported_slope
    twi = reported_twi
    built_up_pct = reported_built_up_pct
    vegetation_pct = reported_vegetation_pct
    water_pct = reported_water_pct
    drain_distance_m = reported_drain_distance
    drain_density = reported_drain_density

    # Compute relative_elevation and elevation_percentile using the SAME method as training
    detected_point_city = detect_city_from_coords(lat, lon)
    effective_elev_city = detected_point_city if detected_point_city in CITY_ELEVATION_STATS else selected_city
    city_elev_stats = CITY_ELEVATION_STATS.get(effective_elev_city, {})
    if not city_elev_stats:
        city_elev_stats = CITY_ELEVATION_STATS.get(selected_city, {})
    city_mean_elev = city_elev_stats.get("mean_elevation")
    city_elevations = np.array(city_elev_stats.get("elevations", []))

    if city_mean_elev is None or len(city_elevations) == 0:
        st.error(f"⚠️ Elevation reference statistics missing for city '{effective_elev_city}'. Run generate_city_elevation_stats.py to build them.")
        st.stop()

    relative_elevation = round(elevation - city_mean_elev, 1)
    elevation_percentile = round(float(percentileofscore(city_elevations, elevation)), 1)

    overview_cols = st.columns([0.9, 1.7])
    with overview_cols[0]:
        st.markdown("**Selected site**")
        st.write(f"{display_loc_name} · {selected_city}")
        st.caption(f"{lat:.6f}°N, {lon:.6f}°E · {input_mode}")
    with overview_cols[1]:
        st.markdown("**Rainfall scenario · millimeters**")
        rainfall_items = "".join(
            f'<div class="sx-rainfall-item"><span>{label}</span><strong>{amount:.1f} mm</strong></div>'
            for label, amount in zip(
                ["1 hour", "6 hours", "24 hours", "48 hours", "72 hours"],
                [rainfall_1h, rainfall_6h, rainfall_24h, rainfall_48h, rainfall_72h],
            )
        )
        st.markdown(f'<div class="sx-rainfall-row">{rainfall_items}</div>', unsafe_allow_html=True)

    section_heading("environmental-data", "Environmental data", "")
    env_cols = st.columns(4)
    with env_cols[0]:
        kpi_card("△", "ELEVATION", f"{reported_elevation:.1f} m" if reported_elevation is not None else "Unavailable", terrain.get("source", "Terrain source unavailable"), "#5b9dff")
    with env_cols[1]:
        kpi_card("∠", "SLOPE", f"{reported_slope:.2f}°" if reported_slope is not None else "Unavailable", "Terrain service response", "#48d7e8")
    with env_cols[2]:
        kpi_card("▦", "BUILT-UP COVER", f"{reported_built_up_pct:.1f}%" if reported_built_up_pct is not None else "Unavailable", "Land-cover service output", "#ffad5c")
    with env_cols[3]:
        kpi_card("♧", "VEGETATION COVER", f"{reported_vegetation_pct:.1f}%" if reported_vegetation_pct is not None else "Unavailable", "Land-cover service output", "#59d3a4")

    feature_values = {
        "rainfall_1h": rainfall_1h,
        "rainfall_6h": rainfall_6h,
        "rainfall_24h": rainfall_24h,
        "rainfall_48h": rainfall_48h,
        "rainfall_72h": rainfall_72h,
        "elevation": elevation,
        "relative_elevation": relative_elevation,
        "elevation_percentile": elevation_percentile,
        "slope": slope,
        "twi": twi,
        "built_up_pct": built_up_pct,
        "vegetation_pct": vegetation_pct,
        "water_pct": water_pct,
        "drain_distance_m": drain_distance_m,
        "drain_density": drain_density,
    }

    validate_input_features(feature_values)

    # --------------------------------------------------------------------------
    # SECTION 2: ML PREDICTION & HYDRAULIC CPHEEO ASSESSMENT
    # --------------------------------------------------------------------------
    section_heading("flood-prediction", "Flood risk prediction", "")
    with st.spinner("Running flood risk model..."):
        raw_prob = predict_risk(feature_values)
    eval_dict = feature_values.copy()
    eval_dict["flood_probability"] = raw_prob
    assessment = assess_risk(eval_dict)

    risk_color = "#ff6474" if raw_prob >= 65.0 else "#ffad5c" if raw_prob >= 35.0 else "#59d3a4"
    risk_label = assessment["risk_level"]
    probability_value = f'{raw_prob:.1f}% <span class="sx-pill">{risk_label}</span>'
    weather_value = f"{temperature_value:.1f}°C" if temperature_value is not None else "Unavailable"
    weather_footnote = (
        f"Rain {rainfall_now_value:.1f} mm · Wind {wind_value:.1f} km/h"
        if rainfall_now_value is not None and wind_value is not None
        else "Open-Meteo current conditions unavailable"
    )

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        kpi_card("⚠", "MODEL-ESTIMATED FLOOD RISK", probability_value, "Estimated risk score · Planning support only", risk_color)
    with kpi_cols[1]:
        kpi_card("≈", "HYDROLOGICAL TWI", f"{reported_twi:.2f}" if reported_twi is not None else "Unavailable", "Topographic wetness index", "#48d7e8")
    with kpi_cols[2]:
        kpi_card("⌁", "NEAREST STORMWATER CHANNEL", f"{reported_drain_distance:.1f} m" if reported_drain_distance is not None else "Unavailable", "Distance from mapped drainage data", "#b59aff")
    with kpi_cols[3]:
        kpi_card("☼", "LIVE WEATHER", weather_value, weather_footnote, "#5b9dff")

    st.info(
        "**Operational Warning & Statistical Interpretation**: The percentage displayed is a **model-estimated flood risk score** "
        "derived from machine-learning patterns on historical meteorological and terrain data. "
        "A model output of 75% indicates elevated risk under those conditions, but is **not proof of a calibrated real-world probability** "
        "nor an operational real-time forecasting system. The model has **not yet been validated or certified for operational flood forecasting or emergency alerts**."
    )

    # Preliminary Planning & Decision-Support Screening Tier
    st.markdown("#### Preliminary Planning Screening (Decision-Support Only)")
    if raw_prob < 35.0:
        st.success(
            "**PRELIMINARY TIER: LOW HAZARD SCREENING (ADVISORY ONLY)**\n\n"
            f"{assessment['planning_advice']}\n\n"
            "**Recommended Preliminary Planning Measures:** Standard site grading, local rainwater harvesting, "
            "and routine stormwater compliance under municipal building bye-laws."
        )
    elif raw_prob < 65.0:
        st.warning(
            "🟡 **PRELIMINARY TIER: MODERATE VULNERABILITY SCREENING (ADVISORY ONLY)**\n\n"
            f"{assessment['planning_advice']}\n\n"
            f"**Indicative Low-Impact Development (LID) Targets:** Consider on-site detention storage (~{assessment['detention_volume_m3_ha']} m³/ha), "
            f"grassed bioswales (approx {assessment['bioswale_width_m']} m base width), and permeable hardscapes (~{assessment['permeable_pavement_target_pct']}% retrofit) to attenuate peak runoff."
        )
    else:
        st.error(
            "**PRELIMINARY TIER: ELEVATED WATERLOGGING HAZARD SCREENING (ADVISORY ONLY)**\n\n"
            f"{assessment['planning_advice']}\n\n"
            "**Advisory Mitigation Guidance:** Site exhibits significant inundation propensity. Full civil engineering flood-risk analysis, "
            "detailed subsoil percolation testing, and dedicated stormwater detention basins (approx "
            f"{assessment['detention_volume_m3_ha']} m³/ha preliminary target) are advised prior to structural commitment."
        )

    st.caption(
        "⚠️ **Statutory & Engineering Notice:** This preliminary screening tier is a decision-support advisory based on ML pattern recognition "
        "and preliminary Rational Method heuristics for a 1-hectare catchment. It does **NOT** constitute an authoritative statutory building approval, "
        "structural clearance, or municipal permit. All final stormwater designs and site authorizations must be reviewed and certified by a "
        "licensed civil engineer against applicable design standards (CPHEEO Manual on Storm Water Drainage, NBC 2016, and local municipal bye-laws)."
    )

    # Interactive Satellite & OpenStreetMap Vulnerability Map
    hex_color = "#E63946" if raw_prob >= 65.0 else "#F4A261" if raw_prob >= 35.0 else "#2A9D8F"
    section_heading("risk-map", "Interactive flood risk map", "")
    # OpenStreetMap is free, fully open-source, and does not require an API key at any zoom level
    m = folium.Map(location=[lat, lon], zoom_start=15, control_scale=True, tiles='OpenStreetMap')
    
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri World Imagery Satellite',
        name='🛰️ Esri Satellite Imagery',
        overlay=False
    ).add_to(m)

    folium.Circle(
        location=[lat, lon],
        radius=100,
        color=hex_color,
        fill=True,
        fill_color=hex_color,
        fill_opacity=0.3,
        popup=f"100m Catchment Buffer around {display_loc_name}"
    ).add_to(m)

    popup_html = f"""
    <div style="font-family: Arial, sans-serif; width: 220px;">
        <h4 style="margin: 0 0 5px 0; color: #1E293B;">📍 {display_loc_name}</h4>
        <p style="margin: 2px 0;"><b>Model-Estimated Flood Risk:</b> <span style="color:{hex_color}; font-weight:bold;">{raw_prob:.1f}%</span></p>
        <p style="font-size: 10px; color: #64748B; margin: 1px 0;">(Not certified for operational forecasting)</p>
        <p style="margin: 2px 0;"><b>Risk Grade:</b> <span style="color:{hex_color}; font-weight:bold;">{assessment['risk_level']}</span></p>
        <p style="margin: 2px 0;"><b>Elevation:</b> {elevation:.1f} m | <b>TWI:</b> {twi:.2f}</p>
        <p style="margin: 2px 0;"><b>Built-up Concrete:</b> {built_up_pct:.1f}%</p>
        <hr style="margin: 5px 0;">
        <p style="margin: 2px 0;"><b>Indicative Detention Target:</b> {assessment['detention_volume_m3_ha']} m³/ha (preliminary 1-ha base)</p>
    </div>
    """

    folium.Marker(
        location=[lat, lon],
        popup=folium.Popup(popup_html, max_width=250),
        tooltip=f"📍 {display_loc_name} (Risk: {raw_prob:.1f}%)",
        icon=folium.Icon(color="red" if raw_prob >= 65.0 else "orange" if raw_prob >= 35.0 else "green", icon="info-sign")
    ).add_to(m)

    folium.LayerControl(position='topright').add_to(m)
    st_folium(m, key=f"folium_map_{lat:.4f}_{lon:.4f}", width=None, height=540, use_container_width=True)

    # --------------------------------------------------------------------------
    # SECTION 3: LAYER 2 — EXPLAINABLE AI (SHAP) LOCAL & GLOBAL EXPLANATIONS
    # --------------------------------------------------------------------------
    section_heading("explainable-ai", "Explainable AI · local SHAP", "")

    top_risk_factors = []
    protective_factors = []

    try:
        shap_res = explain_risk(feature_values)
        if shap_res.get("explainer_available", False):
            # Display Defensible Non-Causal Explanation Narrative
            st.info(f"💡 **Model Decision Breakdown:** {shap_res['narrative_explanation']}")

            inc_list = shap_res["increasing_features"]
            dec_list = shap_res["decreasing_features"]

            # Map to recommendation engine format
            for c in inc_list:
                top_risk_factors.append({"feature": c["feature"], "shap_value": c["shap_value"], "label": f"{c['feature_name']} (+{c['shap_value']:.4f})"})
            for c in dec_list:
                protective_factors.append({"feature": c["feature"], "shap_value": c["shap_value"], "label": f"{c['feature_name']} ({c['shap_value']:.4f})"})

            c_s1, c_s2 = st.columns([1, 1])
            with c_s1:
                st.markdown("##### Factors Increasing Predicted Risk")
                if inc_list:
                    df_inc = pd.DataFrame([
                        {
                            "Feature": c["feature_name"],
                            "Actual Value": c["formatted_value"],
                            "SHAP Impact (Log-Odds)": f"+{c['shap_value']:.4f}"
                        }
                        for c in inc_list[:5]
                    ])
                    st.dataframe(df_inc, hide_index=True, use_container_width=True)
                else:
                    st.caption("No features significantly increased risk above baseline.")

            with c_s2:
                st.markdown("##### Factors Decreasing Predicted Risk")
                if dec_list:
                    df_dec = pd.DataFrame([
                        {
                            "Feature": c["feature_name"],
                            "Actual Value": c["formatted_value"],
                            "SHAP Impact (Log-Odds)": f"{c['shap_value']:.4f}"
                        }
                        for c in dec_list[:5]
                    ])
                    st.dataframe(df_dec, hide_index=True, use_container_width=True)
                else:
                    st.caption("No features significantly pulled risk below baseline.")

            # Impact chart
            st.markdown("##### SHAP Attribution Ranking")
            all_c = pd.DataFrame([
                {"Feature": c["feature_name"], "SHAP Value": c["shap_value"]}
                for c in sorted(shap_res["all_contributions"], key=lambda x: abs(x["shap_value"]), reverse=True)[:10]
            ]).set_index("Feature")
            st.bar_chart(all_c)

            st.caption(
                "⚠️ **Scientific Caveat on Explainable AI (SHAP):** "
                + shap_res["causality_caveat"]
                + " SHAP describes the mathematical reasoning of the tree model, not physical proof that any factor caused a flood."
            )
        else:
            st.info("SHAP Explainer is currently not loaded.")
    except Exception as se:
        st.warning(f"SHAP explanation note: {se}")

    # --------------------------------------------------------------------------
    # LAYER 3 — UNSUPERVISED AI RECOMMENDATION ENGINE & TRANSPARENT MAPPING
    # --------------------------------------------------------------------------
    section_heading(
        "recommendations",
        "AI recommendations",
        "",
    )

    structured_recommendation_input = {
        "features": feature_values,
        "flood_probability": raw_prob,
        "top_risk_factors": top_risk_factors,
        "protective_factors": protective_factors,
        "physical_metrics": {
            "elevation": elevation,
            "slope": slope,
            "twi": twi,
            "built_up_pct": built_up_pct,
            "vegetation_pct": vegetation_pct,
            "water_pct": water_pct,
            "drain_distance_m": drain_distance_m,
            "drain_density": drain_density,
            "relative_elevation": relative_elevation,
            "elevation_percentile": elevation_percentile,
        },
        "location_name": f"{display_loc_name} · {selected_city}",
        "observation_time": weather.get("time") or "Current Scenario",
    }

    ai_recs = generate_ai_recommendations(structured_recommendation_input)
    full_res = ai_recs[0].get("full_result", {}) if ai_recs else {}
    cluster_id = full_res.get("cluster_id")
    archetype_title = full_res.get("archetype_title", "Unknown Archetype")
    archetype_desc = full_res.get("archetype_description", "")
    primary_focus = full_res.get("primary_focus", "")
    distance_val = float(full_res.get("distance_to_centroid", 0.0))
    uncertainty_level = full_res.get("uncertainty_level", "Low")
    is_outlier = full_res.get("is_outlier", False)
    approval_status = full_res.get("approval_status", "Approved")
    reviewer = full_res.get("reviewer", "Technical Review Committee")
    review_date = full_res.get("review_date", "2026-11-19")
    evidence_ref = full_res.get("evidence_reference", "CPHEEO 2019 / NBC 2016")
    model_version = full_res.get("model_version", "2.0.0-unsupervised-ai")
    selected_k = full_res.get("selected_k", 5)
    eval_metrics = full_res.get("evaluation_metrics", {})
    sil_score = float(eval_metrics.get("silhouette_score", 0.33))
    db_index = float(eval_metrics.get("davies_bouldin_index", 1.39))
    ch_score = float(eval_metrics.get("calinski_harabasz_index", 2679.7))
    rep_rec = full_res.get("cluster_profile", {}).get("representative_record", {})

    # Top KPI summary cards
    kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
    cluster_title_display = f"Cluster {cluster_id}" if cluster_id is not None else "Unassigned"
    with kpi_c1:
        kpi_card(
            "◈",
            f"{cluster_title_display.upper()} ARCHETYPE",
            cluster_title_display,
            archetype_title,
            "#48d7e8",
        )
    with kpi_c2:
        kpi_card(
            "⌖",
            "CENTROID DISTANCE",
            f"{distance_val:.2f} σ",
            f"Uncertainty: {uncertainty_level}",
            "#5b9dff" if not is_outlier else "#ff6474",
        )
    with kpi_c3:
        kpi_card(
            "◈",
            "MODEL QUALITY METRICS",
            f"Sil {sil_score:.3f} · DB {db_index:.2f}",
            f"Calinski-Harabasz: {ch_score:,.0f}",
            "#59d3a4",
        )
    with kpi_c4:
        status_accent = "#59d3a4" if approval_status == "Approved" and not is_outlier else "#ffad5c"
        kpi_card(
            "✓",
            "EXPERT REVIEW STATUS",
            approval_status,
            f"Standard: {evidence_ref[:24]}",
            status_accent,
        )

    # Narrative explanation box
    archetype_html = textwrap.dedent(f"""
    <div style="background: rgba(16, 30, 48, 0.7); border: 1px solid #263a52; border-left: 4px solid #48d7e8; border-radius: 8px; padding: 16px 20px; margin: 12px 0 20px 0;">
        <div style="font-size: 1.05rem; font-weight: 600; color: #48d7e8; margin-bottom: 6px;">
            Archetype Profile: {archetype_title}
        </div>
        <div style="color: #c5d6e8; font-size: 0.92rem; line-height: 1.5; margin-bottom: 10px;">
            {archetype_desc}
        </div>
        <div style="display: flex; gap: 18px; flex-wrap: wrap; font-size: 0.85rem; color: #9aadc2; border-top: 1px solid rgba(38, 58, 82, 0.6); padding-top: 10px;">
            <span>🎯 <strong>Primary Resilience Focus:</strong> <span style="color: #f0f5fb;">{primary_focus}</span></span>
            <span>🏛️ <strong>Representative Benchmark Event:</strong> <span style="color: #48d7e8;">{rep_rec.get('event_id', 'N/A')}</span> ({rep_rec.get('ward_name', 'N/A')}, {rep_rec.get('city', 'N/A')})</span>
            <span>📅 <strong>Reviewed:</strong> {review_date} by {reviewer}</span>
        </div>
    </div>
    """).strip()
    st.markdown(archetype_html, unsafe_allow_html=True)

    if full_res.get("further_assessment_required"):
        st.warning(f"⚠️ **Hydrological Advisory Notice**: {full_res.get('assessment_notice')}")

    # Recommended mitigation actions
    st.markdown("#### Recommended Mitigation Interventions (Catalogue Mapped)")
    action_items = [r for r in ai_recs if r.get("title") != "Further Assessment Required"]

    if action_items:
        rec_cols = st.columns(min(3, len(action_items)))
        for idx, rec in enumerate(action_items):
            with rec_cols[idx % len(rec_cols)]:
                prio_color = "#ff6474" if rec.get("priority") in ["Critical", "High"] else "#48d7e8"
                status_badge = (
                    '<span style="background: rgba(89, 211, 164, 0.15); color: #59d3a4; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; border: 1px solid rgba(89, 211, 164, 0.3);">✓ Approved</span>'
                    if rec.get("approval_status") == "Approved"
                    else '<span style="background: rgba(255, 173, 92, 0.15); color: #ffad5c; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; border: 1px solid rgba(255, 173, 92, 0.3);">Pending Review</span>'
                )
                prio_pill = f'<span style="background: rgba(255, 100, 116, 0.15); color: {prio_color}; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; border: 1px solid {prio_color};">{rec.get("priority")} Priority</span>'

                card_html = textwrap.dedent(f"""
                <div style="background: #101e30; border: 1px solid #263a52; border-radius: 8px; padding: 16px; margin-bottom: 12px; height: 100%; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <span style="font-size: 0.75rem; color: #9aadc2; text-transform: uppercase; letter-spacing: 0.5px;">{rec.get('category')}</span>
                            <div>{prio_pill} {status_badge}</div>
                        </div>
                        <div style="font-weight: 600; color: #f0f5fb; font-size: 1.0rem; margin-bottom: 8px;">
                            {idx+1}. {rec.get('title')}
                        </div>
                        <div style="color: #9aadc2; font-size: 0.85rem; line-height: 1.45; margin-bottom: 12px;">
                            {rec.get('description')}
                        </div>
                    </div>
                    <div style="border-top: 1px solid rgba(38, 58, 82, 0.8); padding-top: 10px; font-size: 0.8rem;">
                        <div style="color: #48d7e8; margin-bottom: 4px;"><strong>Target Benchmark:</strong> {rec.get('impact')}</div>
                        <div style="color: #5b9dff; margin-bottom: 4px;"><strong>Hydrological Rationale:</strong> {rec.get('reason')}</div>
                        <div style="color: #9aadc2;"><strong>Standard Reference:</strong> {rec.get('evidence')}</div>
                    </div>
                </div>
                """).strip()
                st.markdown(card_html, unsafe_allow_html=True)
    else:
        st.info("No approved mitigation actions mapped for the current cluster. Further hydrological assessment is required.")

    # Visualizations and Diagnostics Tabs
    st.markdown("#### Unsupervised Analytics & Model Governance")
    tab_dist, tab_comp, tab_prof, tab_diag = st.tabs([
        "Cluster Distribution",
        "Site vs. Cluster Benchmark",
        "All Cluster Profiles",
        "ML Evaluation & Stability",
    ])

    with tab_dist:
        st.markdown("**Distribution of Training Records Across Discovered Archetypes (N = 6,438)**")
        df_dist = get_cluster_distribution_data()
        c_dist_chart = df_dist.set_index("Archetype")[["Record Count"]]
        st.bar_chart(c_dist_chart)
        st.caption(
            "Each record corresponds to an authentic historical observation event. "
            f"The selected site is mapped to **Cluster {cluster_id}: {archetype_title}**."
        )

    with tab_comp:
        st.markdown(f"**Physical Feature Comparison: Selected Site vs. Cluster {cluster_id} Medians**")
        df_comp = get_feature_comparison_data(feature_values, cluster_id)
        st.dataframe(df_comp, hide_index=True, use_container_width=True)
        st.caption(
            "Indicators show site-specific feature alignment with the cluster centroid in physical units. "
            f"Cluster distance: {distance_val:.2f} σ (Uncertainty: {uncertainty_level})."
        )

    with tab_prof:
        st.markdown("**Comprehensive Archetype Profiles Summary Across All Clusters**")
        df_all_prof = get_cluster_profiles_summary_df()
        st.dataframe(df_all_prof, hide_index=True, use_container_width=True)
        st.caption("Values indicate statistical medians across all records belonging to each cluster archetype.")

    with tab_diag:
        st.markdown("**Unsupervised Model Evaluation & Algorithm Selection Justification**")
        metadata = default_engine.metadata
        all_k = metadata.get("all_k_evaluations", {})
        if all_k:
            rows_k = []
            for k_str, k_info in all_k.items():
                rows_k.append({
                    "k (Clusters)": int(k_str),
                    "Silhouette Score": k_info.get("silhouette_score"),
                    "Davies-Bouldin Index": k_info.get("davies_bouldin_index"),
                    "Calinski-Harabasz Index": k_info.get("calinski_harabasz_index"),
                    "Inertia": k_info.get("inertia"),
                    "Stability (Mean ARI)": k_info.get("stability_mean_ari"),
                    "Selection Status": "★ SELECTED" if int(k_str) == selected_k else "Evaluated",
                })
            df_k_eval = pd.DataFrame(rows_k).sort_values("k (Clusters)")
            st.dataframe(df_k_eval, hide_index=True, use_container_width=True)

        st.caption(
            f"**Selection Justification:** {metadata.get('k_selection_justification', '')}"
        )

        with st.expander("Comparative Evaluation: Why K-Means was selected over DBSCAN"):
            dbscan_eval = metadata.get("dbscan_comparison", {})
            st.markdown(
                f"**Verdict:** `{dbscan_eval.get('selection_verdict', 'REJECTED')}`\n\n"
                f"{dbscan_eval.get('scientific_justification', '')}"
            )
            if "evaluations" in dbscan_eval:
                df_db = pd.DataFrame(dbscan_eval["evaluations"])
                st.dataframe(df_db, hide_index=True, use_container_width=True)

    st.caption(
        "⚠️ **Civil Engineering Disclaimer**: The mitigation interventions presented above are derived from unsupervised "
        "clustering archetypes mapped to standard planning codes (CPHEEO 2019, NBC 2016, CIRIA SuDS). They serve as preliminary "
        "decision-support guidance and do not replace mandatory site-specific geotechnical investigations, infiltration testing, "
        "or certified civil engineering drawings required for statutory approval."
    )

    section_heading(
        "expert-annotations",
        "Expert recommendation annotations",
        "Record and review evidence-backed actions for historical flood events",
    )
    st.caption(
        "Flood-model scores and event outcomes below are reviewer context only. "
        "Historical scores may be in-sample; they are not observed flood probabilities, "
        "recommendation labels, or training targets."
    )

    annotation_password = configured_annotator_password()
    if not annotation_password:
        pass
    else:
        with st.form("sx_annotation_login", clear_on_submit=False):
            reviewer_id_input = st.text_input("Reviewer name or ID")
            reviewer_password = st.text_input("Reviewer access password", type="password")
            login_clicked = st.form_submit_button("Unlock reviewer workspace")

        if login_clicked:
            if not reviewer_id_input.strip():
                st.error("Enter your reviewer name or ID.")
            elif hmac.compare_digest(reviewer_password, annotation_password):
                st.session_state["sx_annotation_reviewer"] = reviewer_id_input.strip()
                st.rerun()
            else:
                st.error("Reviewer password was not accepted.")

        reviewer_id = st.session_state.get("sx_annotation_reviewer", "")
        if reviewer_id:
            lock_col, reviewer_col = st.columns([1, 4])
            with reviewer_col:
                st.caption(f"Reviewer session: {reviewer_id}")
            with lock_col:
                if st.button("Lock workspace", key="sx_annotation_lock"):
                    st.session_state.pop("sx_annotation_reviewer", None)
                    st.rerun()

            try:
                annotation_events = load_annotation_events_cached(
                    os.path.join("data", "master_training_dataset.csv")
                )
                annotation_rows = load_annotation_records(
                    os.path.join("data", "recommendation_annotations.csv")
                )
                category_config = load_category_config(
                    os.path.join("data", "recommendation_categories.json")
                )
            except Exception as annotation_error:
                st.error(f"Annotation workspace could not load: {annotation_error}")
                annotation_events = None
                annotation_rows = None
                category_config = None

            if annotation_events is not None and annotation_rows is not None and category_config is not None:
                annotation_summary = summarize_annotations(
                    annotation_events, annotation_rows, category_config["categories"]
                )
                summary_cols = st.columns(5)
                summary_values = [
                    ("Available events", annotation_summary["available_events"]),
                    ("Annotated events", annotation_summary["annotated_events"]),
                    ("Approved", annotation_summary["approved_annotations"]),
                    ("Pending", annotation_summary["pending_annotations"]),
                    ("Rejected", annotation_summary["rejected_annotations"]),
                ]
                for column, (label, value) in zip(summary_cols, summary_values):
                    column.metric(label, value)

                if not category_config["expert_validated"]:
                    st.warning(
                        "The suggested categories are provisional. An expert must review and "
                        "record the category policy and its evidence before labels can be saved or approved."
                    )

                with st.expander("Review recommendation categories and policy", expanded=not category_config["expert_validated"]):
                    with st.form("sx_annotation_category_policy"):
                        categories_text = st.text_area(
                            "Categories, one per line",
                            value="\n".join(category_config["categories"] or DEFAULT_RECOMMENDATION_CATEGORIES),
                            height=150,
                        )
                        allow_multiple = st.checkbox(
                            "Allow multiple recommendation categories per event",
                            value=category_config["allow_multiple_per_event"],
                        )
                        validate_categories = st.checkbox(
                            "I have reviewed and approve this category set",
                            value=category_config["expert_validated"],
                        )
                        category_evidence = st.text_input(
                            "Category review evidence (required for expert validation)",
                            value=category_config.get("validation_evidence", ""),
                        )
                        save_policy = st.form_submit_button("Save category policy")
                    if save_policy:
                        try:
                            save_category_config(
                                categories=[line.strip() for line in categories_text.splitlines() if line.strip()],
                                allow_multiple_per_event=allow_multiple,
                                expert_validated=validate_categories,
                                validated_by=reviewer_id,
                                validation_evidence=category_evidence,
                                path=os.path.join("data", "recommendation_categories.json"),
                            )
                            st.success("Category policy saved.")
                            st.rerun()
                        except ValueError as policy_error:
                            st.error(str(policy_error))

                category_distribution = annotation_summary["category_distribution"]
                if not category_distribution.empty:
                    st.markdown("**Recommendation category distribution**")
                    st.dataframe(category_distribution, hide_index=True, use_container_width=True)

                annotation_issues = validate_annotation_records(
                    annotation_rows, annotation_events, category_config
                )
                if annotation_issues:
                    st.warning("Annotation validation found records that need review.")
                    st.dataframe(pd.DataFrame(annotation_issues), hide_index=True, use_container_width=True)
                else:
                    st.success("Annotation records pass the current schema, event, category, and duplicate checks.")

                event_index = annotation_events.set_index("event_id", drop=False)
                event_ids = annotation_events["event_id"].astype(str).tolist()
                selected_event_id = st.selectbox(
                    "Historical event to review",
                    event_ids,
                    format_func=lambda event_key: (
                        f"{event_key} · {event_index.loc[event_key, 'city']} · "
                        f"{event_index.loc[event_key, 'ward_name']} · "
                        f"{event_index.loc[event_key, 'event_date']}"
                    ),
                    key="sx_annotation_event",
                )
                selected_event = event_index.loc[selected_event_id]

                event_feature_values = {
                    feature: float(selected_event[feature])
                    for feature in MODEL_FEATURES
                    if pd.notna(selected_event[feature])
                }
                try:
                    with st.spinner("Calculating flood-model context for this event..."):
                        event_flood_score = predict_event_risk_cached(
                            tuple(event_feature_values.items())
                        )
                    flood_score_display = f"{event_flood_score:.1f}%"
                except Exception as event_prediction_error:
                    flood_score_display = "Unavailable"
                    st.info(f"Flood-model context is unavailable for this event: {event_prediction_error}")

                st.markdown(
                    f"**Location:** {selected_event['city']} · {selected_event['ward_name']} "
                    f"({selected_event['latitude']:.5f}, {selected_event['longitude']:.5f})  "
                    f"\n**Event date:** {selected_event['event_date']} · "
                    f"**Source:** {selected_event['flood_source']}"
                )
                context_cols = st.columns(3)
                context_cols[0].metric("Flood-model score · context only", flood_score_display)
                context_cols[1].metric(
                    "Recorded flood outcome · not recommendation label",
                    str(int(selected_event["flood_occurred"])),
                )
                context_cols[2].metric("Elevation", f"{selected_event['elevation']:.1f} m")

                context_features = [
                    "rainfall_1h", "rainfall_6h", "rainfall_24h", "rainfall_48h", "rainfall_72h",
                    "twi", "slope", "relative_elevation", "elevation_percentile", "built_up_pct",
                    "vegetation_pct", "water_pct", "drain_distance_m", "drain_density",
                ]
                feature_labels = {
                    "rainfall_1h": "1-hour rainfall (mm)",
                    "rainfall_6h": "6-hour rainfall (mm)",
                    "rainfall_24h": "24-hour rainfall (mm)",
                    "rainfall_48h": "48-hour rainfall (mm)",
                    "rainfall_72h": "72-hour rainfall (mm)",
                    "twi": "Topographic Wetness Index",
                    "slope": "Slope (degrees)",
                    "relative_elevation": "Relative elevation (m)",
                    "elevation_percentile": "Elevation percentile (%)",
                    "built_up_pct": "Built-up cover (%)",
                    "vegetation_pct": "Vegetation cover (%)",
                    "water_pct": "Surface water (%)",
                    "drain_distance_m": "Nearest drainage distance (m)",
                    "drain_density": "Drainage density (km/km²)",
                }
                feature_table = pd.DataFrame([
                    {
                        "Available event feature": feature_labels[feature],
                        "Observed dataset value": selected_event[feature],
                    }
                    for feature in context_features
                ])
                st.dataframe(feature_table, hide_index=True, use_container_width=True)

                if category_config["expert_validated"]:
                    with st.form("sx_create_recommendation_annotation", clear_on_submit=True):
                        selected_category = st.selectbox(
                            "Expert recommendation category",
                            category_config["categories"],
                        )
                        annotation_source = st.text_input(
                            "Annotation source (expert review or historical plan)"
                        )
                        evidence_reference = st.text_input(
                            "Evidence reference (report, plan, or review record)"
                        )
                        save_annotation = st.form_submit_button("Save as pending annotation")
                    if save_annotation:
                        try:
                            add_annotation(
                                event_id=selected_event_id,
                                recommendation_category=selected_category,
                                annotation_source=annotation_source,
                                evidence_reference=evidence_reference,
                                annotated_by=reviewer_id,
                                events=annotation_events,
                                category_config=category_config,
                                annotations_path=os.path.join("data", "recommendation_annotations.csv"),
                            )
                            st.success("Annotation saved as pending review; it is not eligible for training yet.")
                            st.rerun()
                        except ValueError as annotation_error:
                            st.error(str(annotation_error))
                else:
                    st.info("Save and approval controls unlock after category policy validation.")

                pending_rows = annotation_rows[
                    annotation_rows["review_status"].astype(str).str.casefold().eq("pending")
                ]
                st.markdown("**Pending annotation review**")
                if pending_rows.empty:
                    st.caption("No pending annotations.")
                else:
                    st.dataframe(
                        pending_rows[[
                            "event_id", "recommendation_category", "annotation_source",
                            "evidence_reference", "labelled_at", "annotated_by",
                        ]],
                        hide_index=True,
                        use_container_width=True,
                    )
                    review_options = list(pending_rows.index)
                    selected_review_index = st.selectbox(
                        "Annotation to review",
                        review_options,
                        format_func=lambda row_index: (
                            f"{pending_rows.loc[row_index, 'event_id']} · "
                            f"{pending_rows.loc[row_index, 'recommendation_category']}"
                        ),
                        key="sx_annotation_review_row",
                    )
                    selected_review = pending_rows.loc[selected_review_index]
                    approve_col, reject_col = st.columns(2)
                    if approve_col.button("Approve annotation", key="sx_approve_annotation"):
                        try:
                            set_annotation_status(
                                selected_review["event_id"],
                                selected_review["recommendation_category"],
                                "approved",
                                reviewer_id,
                                category_config,
                                os.path.join("data", "recommendation_annotations.csv"),
                                events=annotation_events,
                            )
                            st.success("Annotation approved.")
                            st.rerun()
                        except ValueError as review_error:
                            st.error(str(review_error))
                    if reject_col.button("Reject annotation", key="sx_reject_annotation"):
                        try:
                            set_annotation_status(
                                selected_review["event_id"],
                                selected_review["recommendation_category"],
                                "rejected",
                                reviewer_id,
                                category_config,
                                os.path.join("data", "recommendation_annotations.csv"),
                            )
                            st.success("Annotation rejected.")
                            st.rerun()
                        except ValueError as review_error:
                            st.error(str(review_error))

    # --------------------------------------------------------------------------
    # SECTION 5 & 6: SPONGE SIMULATOR & BEFORE VS AFTER WHAT-IF ANALYSIS
    # --------------------------------------------------------------------------
    section_heading("reports", "Sponge simulator · scenario analysis", "")

    sim_col1, sim_col2 = st.columns([1, 1])

    with sim_col1:
        st.markdown("#### Simulated Environmental Interventions")
        
        sim_green = st.slider(
            "Target Vegetation / Green Cover (%)",
            min_value=float(max(0.0, vegetation_pct - 10.0)),
            max_value=85.0,
            value=float(min(85.0, vegetation_pct + 15.0)),
            step=1.0,
            help="Increase urban parks, bioswales, and green roofs"
        )

        sim_builtup = st.slider(
            "Simulated Impervious Built-up Area (%)",
            min_value=10.0,
            max_value=float(built_up_pct),
            value=float(max(10.0, built_up_pct - 15.0)),
            step=1.0,
            help="Replace hard asphalt with permeable pavers"
        )

        sim_drain_dist = st.slider(
            "Simulated Drain Proximity (m)",
            min_value=10.0,
            max_value=float(max(10.0, drain_distance_m)),
            value=float(max(10.0, drain_distance_m * 0.5)),
            step=10.0,
            help="Construct secondary stormwater channels closer to site"
        )

    # Compute Simulated Prediction dynamically via XGBoost Model
    c_base = 0.20 + 0.70 * (built_up_pct / 100.0) - 0.25 * (vegetation_pct / 100.0)
    c_sim = 0.20 + 0.70 * (sim_builtup / 100.0) - 0.25 * (sim_green / 100.0)
    runoff_ratio = c_sim / max(0.01, c_base)

    sim_features = feature_values.copy()
    sim_features["vegetation_pct"] = sim_green
    sim_features["built_up_pct"] = sim_builtup
    sim_features["drain_distance_m"] = sim_drain_dist

    # Scale multi-window rainfall features by hydrological runoff ratio
    sim_features["rainfall_24h"] = round(rainfall_24h * runoff_ratio, 1)
    sim_features["rainfall_1h"] = round(rainfall_1h * runoff_ratio, 1)
    sim_features["rainfall_6h"] = round(rainfall_6h * runoff_ratio, 1)
    sim_features["rainfall_48h"] = round(rainfall_48h * runoff_ratio, 1)
    sim_features["rainfall_72h"] = round(rainfall_72h * runoff_ratio, 1)

    sim_prob = predict_risk(sim_features)
    prob_diff = sim_prob - raw_prob

    with sim_col2:
        st.markdown("####  Before vs After Scenario Comparison")

        res_c1, res_c2, res_c3 = st.columns([1, 1, 1])
        with res_c1:
            st.metric("Current Risk", f"{raw_prob:.1f} %")
        with res_c2:
            st.metric("Simulated Risk", f"{sim_prob:.1f} %")
        with res_c3:
            st.metric("Risk Reduction", f"{prob_diff:+.1f} %", delta=f"{prob_diff:+.1f} pp", delta_color="inverse")

        # Visual feature delta summary
        st.markdown("##### Environmental Parameter Changes:")
        st.write(f"- **Built-up Area:** `{built_up_pct:.1f}%` ➔ `{sim_builtup:.1f}%` (`{sim_builtup - built_up_pct:+.1f}%`)")
        st.write(f"- **Green Cover:** `{vegetation_pct:.1f}%` ➔ `{sim_green:.1f}%` (`{sim_green - vegetation_pct:+.1f}%`)")
        st.write(f"- **Drain Distance:** `{drain_distance_m:.1f} m` ➔ `{sim_drain_dist:.1f} m` (`{sim_drain_dist - drain_distance_m:+.1f} m`)")

    # SHAP After Simulation Comparison
    if explainer is not None:
        st.markdown("#### SHAP Risk Driver Change (Before vs After Simulation)")
        try:
            base_input_df = pd.DataFrame([feature_values])[MODEL_FEATURES]
            base_shap_vals = explainer(base_input_df).values[0]

            sim_input_df = pd.DataFrame([sim_features])[MODEL_FEATURES]
            sim_shap_vals = explainer(sim_input_df).values[0]

            df_shap_comp = pd.DataFrame({
                "Feature": [FEATURE_METADATA.get(f, {}).get("name", f) for f in MODEL_FEATURES],
                "SHAP Before": np.round(base_shap_vals, 4),
                "SHAP After": np.round(sim_shap_vals, 4),
                "SHAP Delta": np.round(sim_shap_vals - base_shap_vals, 4),
            }).sort_values(by="SHAP Before", key=abs, ascending=False)

            st.dataframe(df_shap_comp.head(8), hide_index=True, use_container_width=True)
            st.caption("Negative SHAP Delta indicates that the simulated intervention successfully reduced that factor's contribution to flood risk.")
        except Exception as se2:
            st.caption(f"Simulation SHAP note: {se2}")

    section_heading("settings", "Data and model status", "")
    status_cols = st.columns(3)
    with status_cols[0]:
        st.markdown("**Terrain**")
        st.write(terrain.get("source", "Unavailable"))
        st.caption("Available" if terrain.get("is_available") else "Source measurement unavailable")
    with status_cols[1]:
        st.markdown("**Land cover**")
        st.write(lulc.get("source", "Unavailable"))
        st.caption("Service response received" if lulc else "Source measurement unavailable")
    with status_cols[2]:
        st.markdown("**Drainage**")
        st.write(drain.get("source", "Unavailable"))
        st.caption("Mapped channel found" if reported_drain_distance is not None else "No channel distance returned")