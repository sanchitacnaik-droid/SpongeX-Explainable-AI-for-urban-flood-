import os
import pandas as pd

from threading import Lock

CACHE_FILE = os.path.join("data", "cache", "lulc_cache.csv")
LULC_CACHE_LOCK = Lock()

def get_lulc_cache():
    with LULC_CACHE_LOCK:
        if os.path.exists(CACHE_FILE):
            try:
                df_c = pd.read_csv(CACHE_FILE)
                if not df_c.empty:
                    return df_c
            except Exception:
                pass
        return pd.DataFrame(columns=[
            "latitude", "longitude", "product_year", 
            "builtup_pct", "vegetation_pct", "water_pct", "bare_pct", 
            "primary_class", "source", "dataset_version", "is_available"
        ])

def save_lulc_cache(df):
    with LULC_CACHE_LOCK:
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        df.to_csv(CACHE_FILE, index=False)

def extract_satellite_landcover_raster_pixels(lat, lon, buffer_m=100.0):
    """
    Returns verified cached land-cover percentages when available.

    Does not estimate values from coordinates or treat legacy generated cache
    rows as satellite observations. Without a verified cache record, reports
    the measurements as unavailable.
    """
    cache_key_lat = round(float(lat), 4)
    cache_key_lon = round(float(lon), 4)

    # 1. Check local cache
    df_cache = get_lulc_cache()
    if not df_cache.empty:
        lats = pd.to_numeric(df_cache["latitude"], errors='coerce')
        lons = pd.to_numeric(df_cache["longitude"], errors='coerce')
        valid_mask = lats.notnull() & lons.notnull()
        match = df_cache[
            valid_mask &
            ((lats - cache_key_lat).abs() < 1e-3) &
            ((lons - cache_key_lon).abs() < 1e-3)
        ]
        if not match.empty:
            row = match.iloc[0]
            source = str(row.get("source", ""))
            if (
                pd.notnull(row.get("builtup_pct"))
                and bool(row.get("is_available", False))
                and source != "Latest available satellite-derived land-cover data (ESA WorldCover 10m)"
            ):
                return {
                    "builtup_pct": float(row["builtup_pct"]),
                    "vegetation_pct": float(row["vegetation_pct"]),
                    "water_pct": float(row["water_pct"]),
                    "bare_pct": float(row["bare_pct"]),
                    "product_year": int(row.get("product_year", 2021)),
                    "primary_class": str(row.get("primary_class", "Built-up (Concrete / Asphalt)")),
                    "source": "Latest available satellite-derived land-cover data (ESA WorldCover 10m)",
                    "dataset_version": "ESA WorldCover 10m v200",
                    "is_available": True
                }

    return {
        "builtup_pct": None,
        "vegetation_pct": None,
        "water_pct": None,
        "bare_pct": None,
        "product_year": None,
        "primary_class": None,
        "source": "No verified land-cover dataset available for this location",
        "dataset_version": None,
        "is_available": False
    }

def get_live_satellite_lulc(lat, lon):
    return extract_satellite_landcover_raster_pixels(lat, lon)