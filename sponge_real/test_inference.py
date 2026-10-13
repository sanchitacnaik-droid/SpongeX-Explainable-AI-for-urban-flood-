import os
import joblib
import pandas as pd
import numpy as np

from risk_model import assess_risk, predict_risk, MODEL_FEATURES
from cartodem_ingestion import get_terrain_metrics_from_cartodem
from live_satellite_lulc_service import get_live_satellite_lulc
from drainage_service import get_stormwater_drainage_info

def run_test():
    """
    Tests direct XGBoost inference pipeline and verifies rainfall slider responsiveness across different rainfall amounts.
    """
    samples = [
        {"location_id": "BLR001", "city": "Bengaluru", "ward_name": "Domlur", "lat": 12.962467, "lon": 77.638196},
        {"location_id": "ALV001", "city": "Aluva", "ward_name": "Eloor", "lat": 10.066996, "lon": 76.298928},
        {"location_id": "CHN001", "city": "Chennai", "ward_name": "Alwarpet", "lat": 13.033860, "lon": 80.254549},
        {"location_id": "MNG001", "city": "Mangaluru", "ward_name": "Bikarnakatte", "lat": 12.885025, "lon": 74.866918}
    ]

    print("\n=======================================================")
    print("      SPONGEX XGBoost DYNAMIC RAINFALL SLIDER TEST")
    print("=======================================================\n")

    rain_scenarios = [10.0, 60.0, 120.0, 250.0]

    for s in samples:
        lat, lon = s["lat"], s["lon"]

        terrain = get_terrain_metrics_from_cartodem(lat, lon)
        lulc = get_live_satellite_lulc(lat, lon)
        drain = get_stormwater_drainage_info(lat, lon)

        elev = float(terrain.get("elevation", 10.0))
        slope = float(terrain.get("slope", 1.5))
        twi = float(terrain.get("twi", 7.5))
        built_up = float(lulc.get("builtup_pct", 65.0))
        veg = float(lulc.get("vegetation_pct", 20.0))
        water = float(lulc.get("water_pct", 3.0))
        raw_drain_dist = drain.get("nearest_drain_m")
        drain_dist = float(raw_drain_dist) if raw_drain_dist is not None else 250.0
        drain_density = float(drain.get("drain_density", 0.002))

        print(f"Target Location: {s['location_id']} | {s['city']} - {s['ward_name']} ({lat}, {lon})")
        print(f" -> Physical Terrain : Elev: {elev}m, Slope: {slope} deg, TWI: {twi:.2f}, Built-up: {built_up}%")
        print(f" -> Stormwater Drain : Nearest Drain: {drain_dist}m (Density: {drain_density:.4f})")
        print(" -> Dynamic Rainfall Slider Response:")

        for r24 in rain_scenarios:
            r1 = round(r24 * 0.28, 1)
            r6 = round(r24 * 0.62, 1)
            r48 = round(r24 * 1.35, 1)
            r72 = round(r24 * 1.58, 1)

            feat_dict = {
                "rainfall_1h": r1,
                "rainfall_6h": r6,
                "rainfall_24h": r24,
                "rainfall_48h": r48,
                "rainfall_72h": r72,
                "elevation": elev,
                "relative_elevation": round(elev - 10.0, 1),
                "elevation_percentile": 50.0,
                "slope": slope,
                "twi": twi,
                "built_up_pct": built_up,
                "vegetation_pct": veg,
                "water_pct": water,
                "drain_distance_m": drain_dist,
                "drain_density": drain_density
            }

            prob = predict_risk(feat_dict)
            eval_dict = feat_dict.copy()
            eval_dict["flood_probability"] = prob
            risk_res = assess_risk(eval_dict)

            print(f"    * 24h Rain: {r24:5.1f} mm | Predicted Risk: {prob:5.1f}% | Risk Grade: {risk_res['risk_level']:<22} | Storage Target: {risk_res['detention_volume_m3_ha']} m3/ha")

        print("-" * 70)

if __name__ == "__main__":
    run_test()
