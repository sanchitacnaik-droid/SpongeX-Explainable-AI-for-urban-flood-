import numpy as np
import pandas as pd
from xgboost import XGBClassifier

df = pd.read_csv("data/master_training_dataset.csv")

from risk_model import MODEL_FEATURES

X = df[MODEL_FEATURES].copy()
y = df["flood_occurred"].copy()

pos_count = int(np.sum(y == 1))
neg_count = int(np.sum(y == 0))
scale_pos_weight = float(neg_count / max(1, pos_count))

monotone_constraints = (1, 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 0, 0, -1)

xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    monotone_constraints=monotone_constraints,
    random_state=42,
    eval_metric="logloss"
)
xgb_model.fit(X, y)

elev, slope, twi, built_up, veg, water, drain_dist, drain_density = 14.0, 0.2, 12.97, 62.0, 20.0, 3.0, 861.7, 3.59

def evaluate_raw(r24):
    r1 = round(r24 * 0.28, 1)
    r6 = round(r24 * 0.62, 1)
    r48 = round(r24 * 1.35, 1)
    r72 = round(r24 * 1.58, 1)

    row = pd.DataFrame([{
        "rainfall_1h": r1, "rainfall_6h": r6, "rainfall_24h": r24, "rainfall_48h": r48, "rainfall_72h": r72,
        "elevation": elev, "relative_elevation": round(elev - 10.0, 1), "elevation_percentile": 50.0,
        "slope": slope, "twi": twi, "built_up_pct": built_up, "vegetation_pct": veg, "water_pct": water,
        "drain_distance_m": drain_dist, "drain_density": drain_density
    }])
    return xgb_model.predict_proba(row[MODEL_FEATURES])[0, 1]

def evaluate_smooth_gaussian(r24, sigma=15.0):
    """
    Gaussian Kernel Soft-Tree Integration over continuous rainfall spectrum.
    Smooths out tree step discontinuities by integrating over a local Gaussian neighborhood.
    """
    offsets = np.linspace(-2 * sigma, 2 * sigma, 15)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()

    probs = []
    for off in offsets:
        r_sample = max(0.0, r24 + off)
        probs.append(evaluate_raw(r_sample))
    
    return float(np.sum(np.array(probs) * weights))

print("=" * 70)
print("GAUSSIAN KERNEL SOFT-TREE SMOOTHING OF XGBOOST PREDICTIONS")
print("=" * 70)
print(f"{'Rain (24h)':<12} | {'Raw XGB Prob':<18} | {'Gaussian Smooth (sigma=15)':<25}")
print("-" * 70)

for r24 in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 170, 200, 250]:
    raw_p = evaluate_raw(r24)
    sm_p = evaluate_smooth_gaussian(r24, sigma=15.0)
    print(f"{r24:<12.1f} | {raw_p*100:<18.2f}% | {sm_p*100:<25.2f}%")
