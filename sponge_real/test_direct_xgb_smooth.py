import numpy as np
import pandas as pd
import joblib

pkg = joblib.load("models/xgboost_risk_model.joblib")
base_model = pkg["base_model"]

from risk_model import MODEL_FEATURES

# Test profile (Eloor, Aluva from user's screenshot)
elev, slope, twi, built_up, veg, water, drain_dist = 17.0, 0.2, 12.97, 56.0, 20.0, 3.0, 250.0

def predict_direct_soft_tree(feature_dict, sigma=20.0):
    X_df = pd.DataFrame([[float(feature_dict[f]) for f in MODEL_FEATURES]], columns=MODEL_FEATURES)
    offsets = np.linspace(-2.0 * sigma, 2.0 * sigma, 15)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()

    n_samples = len(X_df)
    smoothed_probs = np.zeros(n_samples)

    r24_base = X_df["rainfall_24h"].values[0]

    for w, off in zip(weights, offsets):
        X_sampled = X_df.copy()
        for r_col in ["rainfall_1h", "rainfall_6h", "rainfall_24h", "rainfall_48h", "rainfall_72h"]:
            if r_col in X_sampled.columns:
                scale_factor = X_sampled[r_col].values[0] / max(1.0, r24_base)
                X_sampled[r_col] = max(0.0, X_sampled[r_col].values[0] + off * scale_factor)
        
        raw_p = base_model.predict_proba(X_sampled.values)[:, 1][0]
        smoothed_probs[0] += w * raw_p

    return round(float(smoothed_probs[0] * 100.0), 1)

print("=" * 85)
print("TESTING DIRECT XGBOOST SOFT-TREE PROBABILITIES ACROSS SLIDERS")
print("=" * 85)

print("\n--- 1. 24-HOUR EVENT ACCUMULATION SLIDER ---")
print(f"{'24h Rain (mm)':<15} | {'Risk Prob %':<15}")
print("-" * 35)
for r24 in [0, 10, 25, 40, 60, 80, 100, 120, 150, 180, 220, 250]:
    fd = {
        "rainfall_1h": round(r24*0.28, 1), "rainfall_6h": round(r24*0.62, 1), "rainfall_24h": float(r24),
        "rainfall_48h": round(r24*1.35, 1), "rainfall_72h": round(r24*1.58, 1),
        "elevation": elev, "relative_elevation": 7.0, "elevation_percentile": 50.0,
        "slope": slope, "twi": twi, "built_up_pct": built_up, "vegetation_pct": veg,
        "water_pct": water, "drain_distance_m": drain_dist, "drain_density": 0.0
    }
    p = predict_direct_soft_tree(fd)
    print(f"{r24:<15.1f} | {p:<15.1f}%")

print("\n--- 2. 48-HOUR ANTECEDENT ACCUMULATION SLIDER ---")
print(f"{'48h Rain (mm)':<15} | {'Implied 24h Rain':<18} | {'Risk Prob %':<15}")
print("-" * 55)
for r48 in [0, 20, 40, 60, 80, 100, 120, 150, 180, 220, 260, 300]:
    r24 = round(r48 / 1.35, 1)
    fd = {
        "rainfall_1h": round(r48*0.20, 1), "rainfall_6h": round(r48*0.45, 1), "rainfall_24h": r24,
        "rainfall_48h": float(r48), "rainfall_72h": round(r48*1.17, 1),
        "elevation": elev, "relative_elevation": 7.0, "elevation_percentile": 50.0,
        "slope": slope, "twi": twi, "built_up_pct": built_up, "vegetation_pct": veg,
        "water_pct": water, "drain_distance_m": drain_dist, "drain_density": 0.0
    }
    p = predict_direct_soft_tree(fd)
    print(f"{r48:<15.1f} | {r24:<18.1f} | {p:<15.1f}%")
