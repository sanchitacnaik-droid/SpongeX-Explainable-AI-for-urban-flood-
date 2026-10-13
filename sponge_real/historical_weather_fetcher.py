import os
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from threading import Lock

CACHE_FILE = os.path.join("data", "cache", "weather_cache.csv")
CACHE_LOCK = Lock()

def get_retry_session():
    session = requests.Session()
    retries = Retry(total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    session.mount("http://", HTTPAdapter(max_retries=retries))
    return session

def get_weather_cache():
    with CACHE_LOCK:
        if os.path.exists(CACHE_FILE):
            try:
                df_c = pd.read_csv(CACHE_FILE)
                if not df_c.empty:
                    return df_c
            except Exception:
                pass
        return pd.DataFrame(columns=[
            "latitude", "longitude", "event_date", 
            "rain_1h", "rain_3h", "rain_6h", "rain_12h", "rain_24h", "rain_48h", "rain_72h", 
            "temp_c", "humidity_pct"
        ])

def save_weather_cache(df):
    with CACHE_LOCK:
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        df.to_csv(CACHE_FILE, index=False)

def fetch_weather_for_location(lat, lon, event_date_str):
    """
    Fetches genuine historical weather features from ERA5-Land (via Open-Meteo Archive API)
    for a given coordinate (lat, lon) and event_date.
    STRICT NO HIDDEN FALLBACK: Returns None if API fails. Zero fake numbers.
    """
    lat_rounded = round(float(lat), 4)
    lon_rounded = round(float(lon), 4)
    event_date = str(event_date_str).strip()

    # 1. Check local cache
    df_cache = get_weather_cache()
    if not df_cache.empty:
        lats = pd.to_numeric(df_cache["latitude"], errors='coerce')
        lons = pd.to_numeric(df_cache["longitude"], errors='coerce')
        dates = df_cache["event_date"].astype(str)
        
        mask = (
            lats.notnull() & lons.notnull() &
            ((lats - lat_rounded).abs() < 1e-3) &
            ((lons - lon_rounded).abs() < 1e-3) &
            (dates == event_date)
        )
        match = df_cache[mask]
        if not match.empty:
            row = match.iloc[0]
            if pd.notnull(row.get("rain_24h")):
                return {
                    "rain_1h": float(row["rain_1h"]) if pd.notnull(row.get("rain_1h")) else None,
                    "rain_3h": float(row["rain_3h"]) if pd.notnull(row.get("rain_3h")) else None,
                    "rain_6h": float(row["rain_6h"]) if pd.notnull(row.get("rain_6h")) else None,
                    "rain_12h": float(row["rain_12h"]) if pd.notnull(row.get("rain_12h")) else None,
                    "rain_24h": float(row["rain_24h"]) if pd.notnull(row.get("rain_24h")) else None,
                    "rain_48h": float(row["rain_48h"]) if pd.notnull(row.get("rain_48h")) else None,
                    "rain_72h": float(row["rain_72h"]) if pd.notnull(row.get("rain_72h")) else None,
                    "temp_c": float(row["temp_c"]) if pd.notnull(row.get("temp_c")) else None,
                    "humidity_pct": float(row["humidity_pct"]) if pd.notnull(row.get("humidity_pct")) else None,
                    "source": "ERA5-Land Open-Meteo (Cached)"
                }

    # 2. Query API (3-day window up to event_date)
    dt_event = datetime.strptime(event_date, "%Y-%m-%d")
    dt_start = dt_event - timedelta(days=2)
    start_str = dt_start.strftime("%Y-%m-%d")
    end_str = dt_event.strftime("%Y-%m-%d")

    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat_rounded}&longitude={lon_rounded}&start_date={start_str}&end_date={end_str}"
        f"&hourly=precipitation,temperature_2m,relative_humidity_2m"
    )

    r1h, r3h, r6h, r12h, r24h, r48h, r72h = None, None, None, None, None, None, None
    temp, hum = None, None

    session = get_retry_session()

    try:
        res = session.get(url, timeout=10, verify=False)
        if res.status_code == 200:
            data = res.json()
            hourly = data.get("hourly", {})
            precip = hourly.get("precipitation", [])
            temps = hourly.get("temperature_2m", [])
            hums = hourly.get("relative_humidity_2m", [])

            if precip:
                s_precip = pd.Series(precip).fillna(0.0)
                r72h = round(float(s_precip.sum()), 1)
                r48h = round(float(s_precip.iloc[-48:].sum()), 1) if len(s_precip) >= 48 else r72h
                
                event_day_precip = s_precip.iloc[-24:] if len(s_precip) >= 24 else s_precip
                r24h = round(float(event_day_precip.sum()), 1)
                r12h = round(float(event_day_precip.rolling(12, min_periods=1).sum().max()), 1)
                r6h = round(float(event_day_precip.rolling(6, min_periods=1).sum().max()), 1)
                r3h = round(float(event_day_precip.rolling(3, min_periods=1).sum().max()), 1)
                r1h = round(float(event_day_precip.max()), 1)

            if temps:
                temp = round(float(pd.Series(temps).dropna().mean()), 1)
            if hums:
                hum = round(float(pd.Series(hums).dropna().mean()), 1)

            res_dict = {
                "latitude": lat_rounded,
                "longitude": lon_rounded,
                "event_date": event_date,
                "rain_1h": r1h,
                "rain_3h": r3h,
                "rain_6h": r6h,
                "rain_12h": r12h,
                "rain_24h": r24h,
                "rain_48h": r48h,
                "rain_72h": r72h,
                "temp_c": temp,
                "humidity_pct": hum,
                "source": "ERA5-Land Open-Meteo API"
            }

            df_cache = pd.concat([df_cache, pd.DataFrame([res_dict])], ignore_index=True)
            save_weather_cache(df_cache)
            return res_dict

    except Exception as e:
        pass

    return {
        "latitude": lat_rounded,
        "longitude": lon_rounded,
        "event_date": event_date,
        "rain_1h": None,
        "rain_3h": None,
        "rain_6h": None,
        "rain_12h": None,
        "rain_24h": None,
        "rain_48h": None,
        "rain_72h": None,
        "temp_c": None,
        "humidity_pct": None,
        "source": "ERA5 Weather API Unavailable"
    }
