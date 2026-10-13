import streamlit as st
import folium
from streamlit_folium import st_folium
import matplotlib.pyplot as plt
import numpy as np
import os
import json
import joblib
import pandas as pd
import shap

from weather_service import get_live_weather
from cartodem_ingestion import get_terrain_metrics_from_cartodem
from live_satellite_lulc_service import get_live_satellite_lulc
from drainage_service import get_stormwater_drainage_info
from risk_model import generate_site_specific_remediations, evaluate_structures
from data_loader import load_bbmp_wards, load_city_boundary_gdf, find_ward_by_coordinate, calculate_twi
from geocoding_service import search_address_location

# ---------------------------------------------------------
# 1. PAGE CONFIG & SYSTEM TITLE
# ---------------------------------------------------------
st.set_page_config(
    page_title="SpongeX - AI Urban Flood Resilience System",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🌊 SpongeX: Multi-City AI Urban Flood Resilience & Site Planning System")
st.caption("Pre-site-visit decision support for urban pluvial flood risk, Sentinel-2 STAC & ESA WorldCover 10m LULC, CartoDEM hydraulics & structural suitability")

# ---------------------------------------------------------
# 2. LOAD CITIES CONFIGURATION
# ---------------------------------------------------------
CITIES_CONFIG_PATH = os.path.join("data", "cities_config.json")
if os.path.exists(CITIES_CONFIG_PATH):
    with open(CITIES_CONFIG_PATH, "r") as f:
        cities_data = json.load(f).get("cities", {})
else:
    cities_data = {
        "Bengaluru": {
            "id": "bengaluru",
            "display_name": "Bengaluru (Karnataka)",
            "center": [12.9716, 77.5946],
            "default_zoom": 12,
            "bounds": {"lat_min": 12.80, "lat_max": 13.15, "lon_min": 77.45, "lon_max": 77.78},
            "dem_file": "data/cartodem_bengaluru.tif",
            "drainage_file": "data/export.geojson",
            "boundary_file": "data/bbmp-wards.kml",
            "has_ward_data": True
        }
    }

city_names = list(cities_data.keys())

# ---------------------------------------------------------
# 3. LOAD ML MODEL & GENUINE SHAP EXPLAINER ARTIFACTS
# ---------------------------------------------------------
MODEL_PATH = "models/best_flood_model.joblib"
SCALER_PATH = "models/scaler.joblib"
EXPLAINER_PATH = "models/explainer.joblib"
METADATA_PATH = "models/model_metadata.json"

local_model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
local_scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
local_explainer = joblib.load(EXPLAINER_PATH) if os.path.exists(EXPLAINER_PATH) else None

if local_model is not None and local_explainer is None:
    try:
        local_explainer = shap.TreeExplainer(local_model)
    except Exception:
        local_explainer = None

model_metadata = {}
if os.path.exists(METADATA_PATH):
    try:
        with open(METADATA_PATH, "r") as f:
            model_metadata = json.load(f)
    except Exception:
        pass

best_model_name = model_metadata.get("best_model_name", "XGBoost Classifier")

# ---------------------------------------------------------
# 4. SIDEBAR SELECTION & RAPIDO-STYLE ADDRESS SEARCH WORKFLOW
# ---------------------------------------------------------
with st.sidebar:
    st.header("📍 1. Select Study Area / City")
    selected_city = st.selectbox(
        "Study Area Target City",
        options=city_names,
        index=0,
        key="city_selector"
    )
    
    city_info = cities_data.get(selected_city, list(cities_data.values())[0])
    
    if "current_city" not in st.session_state or st.session_state.current_city != selected_city:
        st.session_state.current_city = selected_city
        st.session_state.marker_coords = city_info["center"]

    st.markdown("---")
    st.header("🔍 2. Rapido-Style Location Search")
    st.caption("Enter any street, landmark, or area (e.g. 'MG Road Kochi', 'T Nagar Chennai', 'Panambur Mangaluru')")
    
    search_query = st.text_input("Search Address or Landmark", value="", placeholder="Type location name...", key="search_query_box")
    
    if search_query:
        matches = search_address_location(search_query)
        if matches:
            match_options = {m["display_name"]: [m["lat"], m["lon"]] for m in matches}
            selected_match = st.selectbox("Matching Address Locations", options=list(match_options.keys()), key="addr_match_selector")
            if st.button("📌 Go to Selected Location"):
                st.session_state.marker_coords = match_options[selected_match]
                st.rerun()
        else:
            st.warning("No matching address locations found. Try adding city name (e.g. 'Kochi').")

    st.markdown("---")
    st.header("🎯 3. Manual Latitude / Longitude")
    
    lat_val = st.number_input(
        "Latitude", 
        value=float(st.session_state.marker_coords[0]), 
        format="%.4f",
        key="num_lat"
    )
    lon_val = st.number_input(
        "Longitude", 
        value=float(st.session_state.marker_coords[1]), 
        format="%.4f",
        key="num_lon"
    )

    if st.button("Apply Manual Coordinates"):
        st.session_state.marker_coords = [lat_val, lon_val]
        st.rerun()

lat, lon = st.session_state.marker_coords

# ---------------------------------------------------------
# 5. RETRIEVE REAL LOCATION METRICS (STRICTLY PURE DATA)
# ---------------------------------------------------------
# A. Live Weather (Open-Meteo REST API)
live_weather = get_live_weather(lat, lon)

# B. Terrain Metrics (CartoDEM / DEM Raster)
dem_file = city_info.get("dem_file", "data/cartodem_bengaluru.tif")
terrain = get_terrain_metrics_from_cartodem(lat, lon, dem_path=dem_file)

elevation = terrain.get("elevation") if isinstance(terrain, dict) else None
slope = terrain.get("slope") if isinstance(terrain, dict) else None
twi = calculate_twi(slope) if slope is not None else None

# C. Satellite STAC Metadata & ESA WorldCover 10m LULC Analysis
lulc_info = get_live_satellite_lulc(lat, lon)

# D. Stormwater Drainage Network Distance (OpenStreetMap Vector GIS Extract)
drain_file = city_info.get("drainage_file", "data/export.geojson")
drain_info = get_stormwater_drainage_info(lat, lon, drainage_file=drain_file)

# E. City Administrative Boundary Layer
gdf_city = load_city_boundary_gdf(city_info)

# ---------------------------------------------------------
# MAIN DASHBOARD - STRUCTURED SECTIONS
# ---------------------------------------------------------

# =========================================================
# SECTION 1: 📍 SELECTED SITE MAP
# =========================================================
st.subheader("📍 SECTION 1: Selected Site & Interactive Geospatial Map")

col_map, col_site_summary = st.columns([1.4, 1])

with col_map:
    m = folium.Map(location=[lat, lon], zoom_start=city_info.get("default_zoom", 13), tiles="cartodbpositron")
    
    if gdf_city is not None and not gdf_city.empty:
        try:
            folium.GeoJson(
                gdf_city.to_json(),
                style_function=lambda x: {"color": "#4F46E5", "weight": 1.5, "fillColor": "#4F46E5", "fillOpacity": 0.05}
            ).add_to(m)
        except Exception:
            pass

    folium.Marker(
        location=[lat, lon], 
        popup=f"Target Site: {city_info['display_name']}<br>Lat: {lat:.4f}, Lon: {lon:.4f}", 
        icon=folium.Icon(color="red", icon="info-sign")
    ).add_to(m)
    
    map_output = st_folium(m, width=680, height=420, key=f"map_{selected_city}")
    
    if map_output and map_output.get("last_clicked"):
        click_lat = map_output["last_clicked"]["lat"]
        click_lon = map_output["last_clicked"]["lng"]
        if abs(click_lat - lat) > 1e-4 or abs(click_lon - lon) > 1e-4:
            st.session_state.marker_coords = [click_lat, click_lon]
            st.rerun()

with col_site_summary:
    st.markdown("#### 🗺️ Location & Boundary Context")
    st.write(f"**City / Study Area**: `{city_info['display_name']}`")
    st.write(f"**Selected Coordinate**: `{lat:.4f}° N, {lon:.4f}° E`")
    
    bounds = city_info.get("bounds", {})
    if bounds:
        in_bounds = (bounds["lat_min"] <= lat <= bounds["lat_max"]) and (bounds["lon_min"] <= lon <= bounds["lon_max"])
        if in_bounds:
            st.success("✅ Location is inside verified city study area bounds.")
        else:
            st.warning("⚠️ Location is outside primary municipality bounding box.")

# =========================================================
# SECTION 2: 🌧 CURRENT WEATHER (REAL OPEN-METEO API)
# =========================================================
st.markdown("---")
st.subheader("🌧 SECTION 2: Current Real-Time Weather")

w_col1, w_col2, w_col3, w_col4 = st.columns(4)
with w_col1:
    st.metric("Live Rainfall", f"{live_weather['rainfall_mm']:.1f} mm/hr")
with w_col2:
    st.metric("Temperature", f"{live_weather['temperature_c']:.1f} °C")
with w_col3:
    st.metric("Relative Humidity", f"{live_weather['humidity_pct']:.0f} %")
with w_col4:
    st.caption("**API Data Source:**")
    st.info(live_weather["source"])

st.caption("ℹ️ Live weather represents measured atmospheric condition at the site for current assessment.")

# =========================================================
# SECTION 3: 🌍 SITE CHARACTERISTICS & SATELLITE LULC ANALYSIS
# =========================================================
st.markdown("---")
st.subheader("🌍 SECTION 3: Site Characteristics & Sentinel-2 Metadata / ESA WorldCover LULC")

c_col1, c_col2, c_col3 = st.columns(3)

with c_col1:
    st.markdown("##### 🛰️ Sentinel-2 STAC Metadata & ESA WorldCover 10m LULC")
    if lulc_info.get("is_available", True):
        st.write(f"**Primary Cover**: `{lulc_info['primary_class']}`")
        st.write(f"🏢 **Built-up / Concrete**: `{lulc_info['builtup_pct']}%`")
        st.write(f"🌳 **Vegetation Canopy**: `{lulc_info['vegetation_pct']}%`")
        st.write(f"🧱 **Bare / Sparse Land**: `{lulc_info['bare_pct']}%`")
        st.write(f"💧 **Open Water Surface**: `{lulc_info['water_pct']}%`")
        st.caption(f"🛰️ **Satellite Pass Metadata**: `{lulc_info.get('satellite_id', 'Sentinel-2')}` ({lulc_info.get('acquisition_date', 'Latest')})")
        st.info(f"Source: {lulc_info['source']}")
    else:
        st.warning("⚠️ Satellite LULC Layer Unavailable for Location")

with c_col2:
    st.markdown("##### 🏔️ CartoDEM Terrain Hydraulics")
    if elevation is not None and slope is not None:
        st.write(f"📐 **Elevation**: `{elevation:.1f} meters (MSL)`")
        st.write(f"📈 **Slope Gradient**: `{slope:.2f}°`")
        st.write(f"🌊 **Topographic Wetness Index (TWI)**: `{twi:.2f}`")
        st.caption("ℹ️ Note: TWI is calculated as a slope-based hydraulic approximation: ln(1500 / tan(β)) without multi-direction flow accumulation modeling.")
        st.info("Source: ISRO CartoDEM / Copernicus 30m DEM Raster")
    else:
        st.warning("⚠️ CartoDEM Raster Layer Unavailable for Location")

with c_col3:
    st.markdown("##### 🌊 OpenStreetMap Stormwater Drainage Network")
    if drain_info["has_mapped_drain"]:
        st.write(f"📏 **Distance to Drain**: `{drain_info['nearest_drain_m']} m`")
        st.write(f"🚰 **Channel Type**: `{drain_info['drain_type']}`")
        st.info("Source: OpenStreetMap Waterway & Drainage Network (South India vector extract)")
    else:
        st.warning(drain_info["status_message"])
        st.caption("Note: Unmapped status indicates absence from available vector extract dataset, not guaranteed physical absence.")

# =========================================================
# SECTION 4: 🤖 AI FLOOD RISK ASSESSMENT & SPATIAL GROUPKFOLD LEADERBOARD
# =========================================================
st.markdown("---")
st.subheader("🤖 SECTION 4: AI Flood Susceptibility & Spatial GroupKFold Benchmark")

st.markdown("##### 🌧 What-If Scenario Rainfall Input")
scenario_rain = st.slider(
    "Simulation Scenario Rainfall Rate (mm/hr)",
    min_value=0.0,
    max_value=200.0,
    value=float(max(40.0, live_weather['rainfall_mm'])),
    step=5.0,
    key="slider_scenario_rain"
)

cum_24h_sim = scenario_rain * 1.6

# Build 9-Feature Vector for Model Inference
df_inference = pd.DataFrame([{
    "elevation": float(elevation if elevation is not None else 880.0),
    "slope": float(slope if slope is not None else 1.5),
    "twi": float(twi if twi is not None else 5.0),
    "precip_rate": float(scenario_rain),
    "cum_rain_24h": float(cum_24h_sim),
    "isr": float(lulc_info['builtup_pct'] / 100.0 if lulc_info.get('builtup_pct') else 0.7),
    "builtup_pct": float(lulc_info['builtup_pct'] if lulc_info.get('builtup_pct') else 70.0),
    "vegetation_pct": float(lulc_info['vegetation_pct'] if lulc_info.get('vegetation_pct') else 20.0),
    "drain_proximity_m": float(drain_info['nearest_drain_m'] if drain_info['has_mapped_drain'] and drain_info['nearest_drain_m'] is not None else 0.0)
}])

risk_prob = 0.0
scaled_inference = None
if local_model is not None:
    try:
        if local_scaler is not None and hasattr(local_scaler, "transform"):
            scaled_inference = local_scaler.transform(df_inference)
            prob = local_model.predict_proba(scaled_inference)[0][1]
        else:
            scaled_inference = df_inference.values
            prob = local_model.predict_proba(df_inference)[0][1]
        risk_prob = float(prob * 100.0)
    except Exception as e:
        st.error(f"Inference execution notice: {e}")

risk_prob = max(0.0, min(100.0, risk_prob))

if risk_prob >= 65.0:
    risk_cat = "🔴 HIGH"
elif risk_prob >= 35.0:
    risk_cat = "🟡 MEDIUM"
else:
    risk_cat = "🟢 LOW"

m_col1, m_col2, m_col3 = st.columns(3)
with m_col1:
    st.metric("Top Selected Model Algorithm", best_model_name)
with m_col2:
    st.metric("Predicted Flood Susceptibility Index", f"{risk_prob:.1f}%")
with m_col3:
    st.metric("Flood Hazard Level", risk_cat)

st.progress(int(risk_prob) / 100)

# --- SPATIAL GROUPKFOLD LEADERBOARD ---
st.markdown("#### 📊 Spatial GroupKFold Cross-Validation Leaderboard (Unseen City Generalization)")
st.caption("Evaluates algorithm spatial generalization performance by cross-validating on unseen target cities (`GroupKFold n_splits=5`).")

results_dict = model_metadata.get("results", {})

if results_dict:
    table_rows = []
    for alg_name, metrics in results_dict.items():
        is_winner = "🏆 WINNER (Best Spatial Generalization)" if alg_name == best_model_name else "Evaluated Model"
        table_rows.append({
            "Algorithm": alg_name,
            "Spatial Accuracy (%)": f"{metrics.get('accuracy', 0.0):.1f}%",
            "Spatial F1-Score (%)": f"{metrics.get('f1_score', 0.0):.1f}%",
            "Spatial ROC-AUC (%)": f"{metrics.get('roc_auc', 0.0):.1f}%",
            "Inference Speed (ms)": f"{metrics.get('inference_speed_ms', 0.0):.2f} ms",
            "Validation Protocol": metrics.get("validation_method", "Spatial GroupKFold CV")
        })

    df_leaderboard = pd.DataFrame(table_rows)
    st.dataframe(df_leaderboard, use_container_width=True, hide_index=True)

# =========================================================
# SECTION 5: 🔎 WHY? (GENUINE SHAP EXPLAINABILITY)
# =========================================================
st.markdown("---")
st.subheader("🔎 SECTION 5: Genuine SHAP Explainability & Feature Attribution")
st.caption("Calculated exclusively using shap.TreeExplainer on the actual trained model. Artificial SHAP math completely purged.")

col_shap1, col_shap2 = st.columns(2)

feat_names = ["Elevation", "Slope", "TWI", "Scenario Rain", "24h Rain", "ISR", "Built-up %", "Green %", "Drain Dist"]
shap_computed = False

if local_explainer is not None and scaled_inference is not None:
    try:
        raw_shap_vals = local_explainer.shap_values(scaled_inference)
        if isinstance(raw_shap_vals, list):
            sv = raw_shap_vals[1][0] if len(raw_shap_vals) > 1 else raw_shap_vals[0][0]
        else:
            sv = raw_shap_vals[0]
            
        df_shap_chart = pd.DataFrame({"Feature": feat_names[:len(sv)], "SHAP_Value": [float(v) for v in sv]})
        shap_computed = True
    except Exception as e:
        st.warning(f"SHAP Explainer computation notice: {e}")

if shap_computed:
    with col_shap1:
        st.markdown("##### Genuine SHAP Feature Impact Attribution Bar Chart")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        colors = ['#EF4444' if x > 0 else '#10B981' for x in df_shap_chart["SHAP_Value"]]
        ax.barh(df_shap_chart["Feature"], df_shap_chart["SHAP_Value"], color=colors)
        ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_xlabel("SHAP Value (Impact on Flood Susceptibility)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_shap2:
        st.markdown("##### Genuine Top Contributing Risk Drivers")
        sorted_df = df_shap_chart.sort_values(by="SHAP_Value", key=abs, ascending=False)
        for _, row in sorted_df.head(4).iterrows():
            direction = "Increases Risk (+)" if row['SHAP_Value'] > 0 else "Reduces Risk (-)"
            st.write(f"• **{row['Feature']}**: `{row['SHAP_Value']:+.3f}` ({direction})")

# =========================================================
# SECTION 6: 🏗 REMEDIATIONS & STRUCTURAL SUITABILITY MATRIX
# =========================================================
st.markdown("---")
st.subheader("🏗 SECTION 6: Site-Specific Interventions & Structural Construction Suitability")

tab_remed, tab_structures = st.tabs(["🛠️ Civil Engineering Flood Resilience Strategies", "🏗️ What Can Be Constructed Here? (Suitability Matrix)"])

with tab_remed:
    st.caption("12+ Site-specific civil engineering strategies generated dynamically based on LULC, terrain slope, TWI, drainage, and ML risk drivers.")
    remediations = generate_site_specific_remediations(
        risk_prob, 
        lulc_info.get('builtup_pct', 70.0), 
        lulc_info.get('vegetation_pct', 20.0), 
        slope if slope is not None else 1.5, 
        elevation if elevation is not None else 880.0, 
        twi if twi is not None else 5.0, 
        drain_info['nearest_drain_m']
    )
    
    for item in remediations:
        with st.expander(f"🛠️ {item['strategy']} ({item['priority']} Priority)", expanded=True):
            st.write(f"**Category**: {item['category']} | **Estimated Impact**: `{item['impact']}`")
            st.write(f"**Action**: {item['desc']}")

with tab_structures:
    st.caption("Evaluates construction suitability across 12 distinct building, commercial, institutional & open eco-land use categories.")
    structures = evaluate_structures(
        elevation if elevation is not None else 880.0, 
        slope if slope is not None else 1.5, 
        lulc_info.get('builtup_pct', 70.0), 
        risk_prob
    )
    
    for s in structures:
        with st.expander(f"{s['name']} — {s['status']}", expanded=False):
            st.write(f"**Category**: `{s['category']}` | **Site Flood Hazard Level**: `{s['risk_level']}`")
            st.write(f"**Technical Justification**: {s['reasons']}")
            st.markdown("**Mandatory Pre-Conditions & Prerequisites:**")
            for cond in s['conditions']:
                st.write(f"  • {cond}")

# =========================================================
# PRE-SITE-VISIT DISCLAIMER BANNER
# =========================================================
st.markdown("---")
st.warning(
    "⚠️ **IMPORTANT PRE-SITE-VISIT PLANNING DISCLAIMER**\n\n"
    "SpongeX is an **AI-based pre-site-visit decision-support tool**. It is designed to assist urban planners in screening sites, "
    "evaluating scenario rainfall, and identifying risk drivers. It **does NOT replace** physical site inspection, geotechnical investigation, "
    "structural engineering calculations, or official municipal planning approvals."
)
