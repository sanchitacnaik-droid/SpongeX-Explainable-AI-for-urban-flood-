import pandas as pd
from risk_model import load_artifacts, assess_risk

model, explainer, features = load_artifacts()

# Eloor, Aluva physical features from user's screenshot
elev = 17.0
slope = 0.2
twi = 12.97
built_up = 56.0
veg = 20.0
water = 3.0
drain_dist = 250.0

print("=" * 80)
print("TESTING 48-HOUR ANTECEDENT ACCUMULATION SLIDER PROGRESSION (ELOOR, ALUVA)")
print("=" * 80)
print(f"{'48h Rain (mm)':<15} | {'Implied 24h Rain':<18} | {'Predicted Risk %':<18} | {'Risk Grade':<22}")
print("-" * 80)

for r48 in range(0, 310, 20):
    r24 = round(r48 / 1.35, 1)
    r1 = round(r48 * 0.20, 1)
    r6 = round(r48 * 0.45, 1)
    r72 = round(r48 * 1.17, 1)

    input_df = pd.DataFrame([{
        "rainfall_1h": r1, "rainfall_6h": r6, "rainfall_24h": r24, "rainfall_48h": float(r48), "rainfall_72h": r72,
        "elevation": elev, "relative_elevation": 7.0, "elevation_percentile": 50.0,
        "slope": slope, "twi": twi, "built_up_pct": built_up, "vegetation_pct": veg,
        "water_pct": water, "drain_distance_m": drain_dist, "drain_density": 0.0
    }])

    prob = float(model.predict_proba(input_df)[0, 1] * 100.0)

    eval_dict = input_df.to_dict(orient="records")[0]
    eval_dict["flood_probability"] = prob
    res = assess_risk(eval_dict)

    print(f"{r48:<15.1f} | {r24:<18.1f} | {prob:<18.1f}% | {res['risk_level']:<22}")
