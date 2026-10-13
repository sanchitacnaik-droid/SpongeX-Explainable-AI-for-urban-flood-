import numpy as np
import pandas as pd
from risk_model import load_artifacts

model, explainer, features = load_artifacts()

# Eloor, Aluva physical features from app: elev=17, slope=0.2, twi=12.97, built_up=56, drain_dist=250
r48_val = 100.0
r24_val = round(r48_val / 1.35, 1) # 74.1 mm
r1_val = round(r48_val * 0.20, 1)  # 20.0 mm
r6_val = round(r48_val * 0.45, 1)  # 45.0 mm
r72_val = round(r48_val * 1.17, 1) # 117.0 mm

input_df = pd.DataFrame([{
    "rainfall_1h": r1_val,
    "rainfall_6h": r6_val,
    "rainfall_24h": r24_val,
    "rainfall_48h": r48_val,
    "rainfall_72h": r72_val,
    "elevation": 17.0,
    "relative_elevation": 7.0,
    "elevation_percentile": 50.0,
    "slope": 0.2,
    "twi": 12.97,
    "built_up_pct": 56.0,
    "vegetation_pct": 20.0,
    "water_pct": 3.0,
    "drain_distance_m": 250.0,
    "drain_density": 0.0
}])

print("Testing exact user scenario from screenshot (Eloor, 48h rain = 100mm):")
print(f"Features: r1={r1_val}, r6={r6_val}, r24={r24_val}, r48={r48_val}, r72={r72_val}")

prob = float(model.predict_proba(input_df)[0, 1] * 100.0)
print(f"Model predict_proba: {prob:.2f}%")

# Let's check raw XGBoost base prediction on this exact row without Gaussian offset smoothing:
raw_p = model.base_model.predict_proba(input_df[features].values)[:, 1][0]
cal_p = model.calibrator.predict_proba([[raw_p]])[0, 1]
print(f"Raw Base XGB prob: {raw_p*100:.2f}% | Platt prob: {cal_p*100:.2f}%")
