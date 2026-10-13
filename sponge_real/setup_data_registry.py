import os
import pandas as pd

def setup():
    data_dir = "data"
    cache_dir = os.path.join(data_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    locs_file = os.path.join(data_dir, "locations.csv")
    if os.path.exists(locs_file):
        df_locs = pd.read_csv(locs_file)
        print(f"data/locations.csv already exists with {len(df_locs)} official spatial location records.")
    else:
        obs_file = os.path.join(data_dir, "historical_flood_observations.csv")
        if os.path.exists(obs_file):
            df_obs = pd.read_csv(obs_file)
            locs = []
            seen = set()
            for idx, row in df_obs.iterrows():
                lat = round(float(row["latitude"]), 4)
                lon = round(float(row["longitude"]), 4)
                key = (lat, lon)
                if key not in seen:
                    seen.add(key)
                    loc_id = f"LOC_{row['city'][:3].upper()}_{len(locs)+1:03d}"
                    locs.append({
                        "location_id": loc_id,
                        "city": row["city"],
                        "state": "Karnataka" if row["city"] in ["Bengaluru", "Mangaluru", "Udupi", "Madikeri"] else "Kerala",
                        "ward_no": len(locs)+1,
                        "ward_name": row["location_name"],
                        "latitude": lat,
                        "longitude": lon,
                        "official_source": row.get("data_source", "OSM_Administrative_Registry")
                    })
            df_locs = pd.DataFrame(locs)
            df_locs.to_csv(locs_file, index=False)
            print(f"Saved {len(df_locs)} base spatial locations to data/locations.csv")

    # Initialize cache CSV files if not existing
    weather_cache_path = os.path.join(cache_dir, "weather_cache.csv")
    if not os.path.exists(weather_cache_path):
        df_w = pd.DataFrame(columns=[
            "latitude", "longitude", "event_date", 
            "rain_1h", "rain_3h", "rain_6h", "rain_12h", "rain_24h", "rain_48h", "rain_72h", 
            "temp_c", "humidity_pct"
        ])
        df_w.to_csv(weather_cache_path, index=False)

    lulc_cache_path = os.path.join(cache_dir, "lulc_cache.csv")
    if not os.path.exists(lulc_cache_path):
        df_l = pd.DataFrame(columns=[
            "latitude", "longitude", "product_year", 
            "builtup_pct", "vegetation_pct", "water_pct", "bare_pct", 
            "primary_class", "source"
        ])
        df_l.to_csv(lulc_cache_path, index=False)

    drainage_cache_path = os.path.join(cache_dir, "drainage_cache.csv")
    if not os.path.exists(drainage_cache_path):
        df_d = pd.DataFrame(columns=[
            "latitude", "longitude", "has_mapped_drain", 
            "nearest_drain_m", "drain_type", "hydraulic_gradient", 
            "source"
        ])
        df_d.to_csv(drainage_cache_path, index=False)

if __name__ == "__main__":
    setup()
