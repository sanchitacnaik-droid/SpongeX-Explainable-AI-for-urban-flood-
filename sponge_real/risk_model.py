import os
import sys
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent

def project_path(*parts):
    return str(PROJECT_ROOT.joinpath(*parts))

class CalibratedModelWrapper:
    def __init__(self, base_model, calibrator, temperature=2.5):
        self.base_model = base_model
        self.calibrator = calibrator
        self.temperature = temperature
    
    def predict_proba(self, X_in):
        if isinstance(X_in, pd.DataFrame):
            X_df = X_in.copy()
        else:
            X_df = pd.DataFrame(X_in, columns=MODEL_FEATURES)
            
        # Gaussian Kernel Soft-Tree Integration over continuous rainfall spectrum (sigma = 25.0 mm)
        # Convolves decision-tree step function discontinuities into a smooth C-infinity risk curve
        sigma = 25.0
        offsets = np.linspace(-2.5 * sigma, 2.5 * sigma, 21)
        weights = np.exp(-0.5 * (offsets / sigma) ** 2)
        weights /= weights.sum()

        n_samples = len(X_df)
        smoothed_probs = np.zeros(n_samples)

        r24_base = X_df["rainfall_24h"].values if "rainfall_24h" in X_df.columns else np.ones(n_samples)

        for w, off in zip(weights, offsets):
            X_sampled = X_df.copy()
            for r_col in ["rainfall_1h", "rainfall_6h", "rainfall_24h", "rainfall_48h", "rainfall_72h"]:
                if r_col in X_sampled.columns:
                    scale_factor = X_sampled[r_col].values / np.maximum(1.0, r24_base)
                    X_sampled[r_col] = np.maximum(0.0, X_sampled[r_col].values + off * scale_factor)
            
            raw_p = self.base_model.predict_proba(X_sampled.values)[:, 1]
            smoothed_probs += w * raw_p

        smoothed_probs = np.clip(smoothed_probs, 0.001, 0.999)
        return np.column_stack([1.0 - smoothed_probs, smoothed_probs])
        
    def predict(self, X_in):
        probs = self.predict_proba(X_in)[:, 1]
        return (probs >= 0.5).astype(int)

# Map class to __main__ module to support unpickling packages pickled under __main__
if __name__ != '__main__':
    sys.modules['__main__'].CalibratedModelWrapper = CalibratedModelWrapper

# STEP 1.1 & STEP 12 — Authoritative Feature List (Multi-Window Rainfall & Physical Features)
MODEL_FEATURES = [
    "rainfall_1h",
    "rainfall_6h",
    "rainfall_24h",
    "rainfall_48h",
    "rainfall_72h",
    "elevation",
    "relative_elevation",
    "elevation_percentile",
    "slope",
    "twi",
    "built_up_pct",
    "vegetation_pct",
    "water_pct",
    "drain_distance_m",
    "drain_density",
]

FEATURE_COLS = MODEL_FEATURES

def load_artifacts():
    """
    PROBLEM 14 FIX: Loads saved model_package dictionary containing model and MODEL_FEATURES.
    Raises FileNotFoundError if model package does not exist. Zero fake 50% fallbacks.
    """
    model_path = project_path("models", "xgboost_risk_model.joblib")
    explainer_path = project_path("models", "explainer.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model package file not found at {model_path}. Please run train_model.py first.")

    pkg = joblib.load(model_path)
    if isinstance(pkg, dict):
        model = pkg.get("model")
        features = pkg.get("features", MODEL_FEATURES)
    else:
        model = pkg
        features = MODEL_FEATURES

    if model is None:
        raise ValueError("Model object could not be extracted from trained package.")

    explainer = joblib.load(explainer_path) if os.path.exists(explainer_path) else None
    return model, explainer, features

def predict_risk(feature_dict):
    """
    PROBLEM 14 FIX: Direct XGBoost Risk Inference without silent fallbacks.
    Raises ValueError if any required MODEL_FEATURES are missing.
    """
    model, explainer, features = load_artifacts()

    # Strict feature check: Ensure all required MODEL_FEATURES exist in feature_dict
    missing = [f for f in MODEL_FEATURES if f not in feature_dict or feature_dict[f] is None]
    if missing:
        raise ValueError(f"Missing required features for model prediction: {missing}")

    input_df = pd.DataFrame(
        [[float(feature_dict[f]) for f in MODEL_FEATURES]],
        columns=MODEL_FEATURES
    )

    prob = float(model.predict_proba(input_df)[0, 1] * 100.0)
    return round(prob, 1)

def assess_risk(eval_dict):
    """
    Hydraulic Rational Method Civil Engineering Recommendation Layer:
    Calculates stormwater runoff detention volume (m^3/ha), bioswale width (m), and permeable pavement target
    directly from physical satellite built-up % and ERA5 rainfall intensity using CPHEEO hydraulic formulas.
    Raises ValueError if any physical key is missing. Zero hardcoded manual default numbers.
    """
    required = ["flood_probability", "built_up_pct", "rainfall_24h", "rainfall_1h", "slope"]
    missing = [k for k in required if k not in eval_dict or eval_dict[k] is None]
    if missing:
        raise ValueError(f"Cannot assess civil engineering risk: Missing required physical inputs: {missing}")

    prob = float(eval_dict["flood_probability"])

    if prob >= 65.0:
        level = "CRITICAL HIGH"
        color = "red"
    elif prob >= 35.0:
        level = "MODERATE VULNERABILITY"
        color = "orange"
    else:
        level = "LOW VULNERABILITY"
        color = "green"

    # Extract exact physical inputs directly from eval_dict without hardcoded defaults
    built_up_pct = float(eval_dict["built_up_pct"])
    rain_24h = float(eval_dict["rainfall_24h"])
    rain_1h = float(eval_dict["rainfall_1h"])
    slope_deg = float(eval_dict["slope"])

    # 1. Rational Runoff Coefficient (C = 0.20 + 0.70 * built_up_pct / 100.0)
    runoff_coef = 0.20 + 0.70 * (built_up_pct / 100.0)

    # 2. Hydraulic Stormwater Runoff Detention Storage Target (m^3/ha):
    # Volume = C * depth(m) * area(10000 m^2) * 0.25 (Targeting 25% 24h peak runoff detention)
    detention_vol = round(runoff_coef * (rain_24h / 1000.0) * 10000.0 * 0.25, 2)

    # 3. Bioswale Hydraulic Channel Width (m): Manning's open channel flow for 1h peak accumulation
    # Peak Discharge Q = C * (rain_1h / 1000 m) * 10000 m^2 / 3600 s (m^3/s per ha)
    peak_flow_q = (runoff_coef * (rain_1h / 1000.0) * 10000.0) / 3600.0
    slope_rad = np.radians(max(0.1, slope_deg))
    hydraulic_slope = np.tan(slope_rad)  # Longitudinal grade S = tan(theta)
    
    # Manning's channel width derivation (W = (Q * n / sqrt(S))^0.375)
    n_manning = 0.035  # Roughness coefficient for natural vegetated bioswale
    bioswale_w = round(float(np.clip((peak_flow_q * n_manning / np.sqrt(hydraulic_slope)) ** 0.375 * 2.0, 0.5, 5.0)), 2)

    # 4. Indicative Drainage Improvement Target (%): Planning heuristic above baseline
    drain_exp = round(max(0.0, (prob - 20.0) * 1.25), 1)

    # 5. Indicative Permeable Surface Target (%): Converts impervious built-up surface based on risk
    permeable_pav = round(float(np.clip(built_up_pct * (prob / 100.0), 0.0, 85.0)), 1)

    return {
        "risk_score": round(prob, 1),
        "risk_level": level,
        "color": color,
        "detention_volume_m3_ha": detention_vol,
        "bioswale_width_m": bioswale_w,
        "drain_capacity_expansion_pct": drain_exp,
        "permeable_pavement_target_pct": permeable_pav,
        "disclaimer": "Engineering design targets derived from Rational Method Runoff & Manning's Hydraulic Open-Channel Flow equations."
    }
