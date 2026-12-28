import numpy as np
import pandas as pd
import joblib

pkg = joblib.load("models/xgboost_risk_model.joblib")
base_model = pkg["base_model"]
calibrator = pkg["model"].calibrator

print("Comparing Raw XGBoost Probability vs Platt Calibrator Probability:")
print(f"{'Raw XGB Prob':<20} | {'Platt Calibrator Output':<25}")
print("-" * 50)

for p in np.linspace(0.01, 0.99, 15):
    cal_out = calibrator.predict_proba([[p]])[0, 1]
    print(f"{p*100:<20.2f}% | {cal_out*100:<25.2f}%")
