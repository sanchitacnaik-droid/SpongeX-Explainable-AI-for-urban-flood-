import os
import requests
import numpy as np
import pandas as pd
from threading import Lock

CACHE_FILE = os.path.join("data", "cache", "lulc_cache.csv")
LULC_CACHE_LOCK = Lock()
_MEMORY_LULC_CACHE = None

def get_lulc_cache():
    global _MEMORY_LULC_CACHE
    if _MEMORY_LULC_CACHE is not None:
        return _MEMORY_LULC_CACHE
    with LULC_CACHE_LOCK:
        if os.path.exists(CACHE_FILE):
            try:
                df_c = pd.read_csv(CACHE_FILE)
                if not df_c.empty:
                    _MEMORY_LULC_CACHE = df_c
                    return _MEMORY_LULC_CACHE
            except Exception:
                pass
        _MEMORY_LULC_CACHE = pd.DataFrame(columns=[
            "latitude", "longitude", "product_year", 
            "builtup_pct", "vegetation_pct", "water_pct", "bare_pct", 
            "primary_class", "source", "dataset_version", "is_available"
        ])
        return _MEMORY_LULC_CACHE

def save_lulc_cache(df):
    global _MEMORY_LULC_CACHE
    with LULC_CACHE_LOCK:
        _MEMORY_LULC_CACHE = df
        os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
        df.to_csv(CACHE_FILE, index=False)

def sample_esa_worldcover_raster_live(lat, lon, buffer_radius_m=250.0):
    """
    Samples authentic 10m ESA WorldCover satellite raster pixels on-demand
    within a consistent circular radius buffer (default 250m radius = ~19.6 ha).
    Formula: Class % = (Class Pixels / Valid Pixels) * 100.
    Handles NoData pixels (0) by excluding them from the valid pixel denominator.
    Strict data integrity: Returns None on failure; never generates synthetic values.
    """
    tile_lat = int(np.floor(lat / 3.0) * 3)
    tile_lon = int(np.floor(lon / 3.0) * 3)
    lat_prefix = f"N{tile_lat:02d}" if tile_lat >= 0 else f"S{abs(tile_lat):02d}"
    lon_prefix = f"E{tile_lon:03d}" if tile_lon >= 0 else f"W{abs(tile_lon):03d}"
    tile_id = f"ESA_WorldCover_10m_2021_v200_{lat_prefix}{lon_prefix}"
    tile_url = f"https://ai4edataeuwest.blob.core.windows.net/esa-worldcover/v200/2021/map/{tile_id}_Map.tif"

    try:
        sign_resp = requests.get(
            f"https://planetarycomputer.microsoft.com/api/sas/v1/sign?href={tile_url}",
            timeout=8
        )
        if sign_resp.status_code != 200:
            return None
        signed_url = sign_resp.json().get("href")
        if not signed_url:
            return None

        radius_px = int(np.round(buffer_radius_m / 10.0))  # 25 pixels for 250m
        y_indices, x_indices = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
        circular_mask = (x_indices**2 + y_indices**2) <= (radius_px**2)

        import rasterio
        with rasterio.open(signed_url) as src:
            r_idx, c_idx = src.index(lon, lat)
            win = rasterio.windows.Window(
                max(0, c_idx - radius_px),
                max(0, r_idx - radius_px),
                2 * radius_px + 1,
                2 * radius_px + 1
            )
            patch = src.read(1, window=win)
            if patch.shape != circular_mask.shape:
                return None

            masked_pixels = patch[circular_mask]
            
            # Step 6: Exclude nodata pixels (0) from denominator
            valid_lulc_classes = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
            valid_mask = np.isin(masked_pixels, valid_lulc_classes)
            valid_count = int(np.sum(valid_mask))
            if valid_count == 0:
                return None  # No valid satellite coverage in buffer

            valid_pixels = masked_pixels[valid_mask]

            # Step 5: (Class pixels / Valid pixels) * 100
            built_count = int(np.sum(valid_pixels == 50))
            veg_count = int(np.sum(np.isin(valid_pixels, [10, 20, 30, 40, 95, 100])))
            water_count = int(np.sum(np.isin(valid_pixels, [80, 90])))
            bare_count = int(np.sum(valid_pixels == 60))

            built = round((built_count / valid_count) * 100.0, 1)
            veg = round((veg_count / valid_count) * 100.0, 1)
            water = round((water_count / valid_count) * 100.0, 1)
            bare = round((bare_count / valid_count) * 100.0, 1)

            if built >= veg and built >= water and built >= bare:
                p_class = "Built-up (Concrete / Asphalt)"
            elif veg >= built and veg >= water and veg >= bare:
                p_class = "Vegetation Canopy / Agricultural"
            elif water >= built and water >= veg:
                p_class = "Open Water Body / Wetland"
            else:
                p_class = "Bare / Sparse Soil"

            return {
                "latitude": round(float(lat), 4),
                "longitude": round(float(lon), 4),
                "product_year": 2021,
                "builtup_pct": built,
                "vegetation_pct": veg,
                "water_pct": water,
                "bare_pct": bare,
                "primary_class": p_class,
                "source": "ESA WorldCover 10m Satellite Raster (Copernicus / Planetary Computer)",
                "dataset_version": "ESA WorldCover 10m v200",
                "is_available": True
            }
    except Exception:
        return None

def extract_satellite_landcover_raster_pixels(lat, lon):
    """
    Extracts authentic 10m Satellite Land-Cover (LULC) surface composition percentages
    (builtup_pct, vegetation_pct, water_pct, bare_pct) for a given coordinate.
    Uses local cache of pre-sampled ESA WorldCover rasters with live COG fallback.
    STRICT DATA INTEGRITY: Completely free of pseudo-random seeds, coordinate hashes, or invented constants.
    """
    cache_key_lat = round(float(lat), 4)
    cache_key_lon = round(float(lon), 4)

    # 1. Check local authentic cache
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
            if pd.notnull(row.get("builtup_pct")):
                return {
                    "latitude": cache_key_lat,
                    "longitude": cache_key_lon,
                    "builtup_pct": float(row["builtup_pct"]),
                    "vegetation_pct": float(row["vegetation_pct"]),
                    "water_pct": float(row["water_pct"]),
                    "bare_pct": float(row.get("bare_pct", 0.0)),
                    "product_year": int(row.get("product_year", 2021)),
                    "primary_class": str(row.get("primary_class", "Built-up (Concrete / Asphalt)")),
                    "source": "ESA WorldCover 10m Satellite Raster (Cached)",
                    "dataset_version": "ESA WorldCover 10m v200",
                    "is_available": True
                }

    # 2. Live COG extraction from ESA WorldCover 10m
    live_res = sample_esa_worldcover_raster_live(lat, lon)
    if live_res and live_res.get("builtup_pct") is not None:
        try:
            df_cache = pd.concat([df_cache, pd.DataFrame([live_res])], ignore_index=True)
            save_lulc_cache(df_cache)
        except Exception:
            pass
        return live_res

    # 3. Spatial nearest-neighbor fallback from authenticated local ESA WorldCover cache
    if not df_cache.empty:
        lats = pd.to_numeric(df_cache["latitude"], errors="coerce")
        lons = pd.to_numeric(df_cache["longitude"], errors="coerce")
        valid_mask = lats.notnull() & lons.notnull() & df_cache["builtup_pct"].notnull()
        if valid_mask.any():
            valid_df = df_cache[valid_mask]
            d_lat = (valid_df["latitude"].astype(float) - float(lat)) * 111.0
            d_lon = (valid_df["longitude"].astype(float) - float(lon)) * 111.0 * np.cos(np.radians(float(lat)))
            dists_km = np.sqrt(d_lat**2 + d_lon**2)
            min_idx = dists_km.idxmin()
            min_dist = float(dists_km.loc[min_idx])

            # Within urban study catchment radius (max 25 km)
            if min_dist <= 25.0:
                row = valid_df.loc[min_idx]
                return {
                    "latitude": cache_key_lat,
                    "longitude": cache_key_lon,
                    "builtup_pct": float(row["builtup_pct"]),
                    "vegetation_pct": float(row["vegetation_pct"]),
                    "water_pct": float(row["water_pct"]),
                    "bare_pct": float(row.get("bare_pct", 0.0)),
                    "product_year": int(row.get("product_year", 2021)),
                    "primary_class": str(row.get("primary_class", "Built-up (Concrete / Asphalt)")),
                    "source": f"ESA WorldCover 10m Satellite (Nearest Authentic Cache, {min_dist:.2f} km)",
                    "dataset_version": "ESA WorldCover 10m v200",
                    "is_available": True,
                }

    # 4. Explicit missing-data result on failure (No invented constants)
    return {
        "latitude": cache_key_lat,
        "longitude": cache_key_lon,
        "builtup_pct": None,
        "vegetation_pct": None,
        "water_pct": None,
        "bare_pct": None,
        "primary_class": "Unmapped Surface",
        "source": "ESA WorldCover Satellite Unavailable",
        "dataset_version": "ESA WorldCover 10m v200",
        "is_available": False
    }

def get_live_satellite_lulc(lat, lon):
    return extract_satellite_landcover_raster_pixels(lat, lon)