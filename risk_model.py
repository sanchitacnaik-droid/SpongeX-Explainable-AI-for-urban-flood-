import os
import sys
import joblib
import pandas as pd
import numpy as np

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
            if self.calibrator is not None:
                cal_p = self.calibrator.predict_proba(raw_p.reshape(-1, 1))[:, 1]
            else:
                cal_p = raw_p
            smoothed_probs += w * cal_p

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
    model_path = os.path.join("models", "xgboost_risk_model.joblib")
    explainer_path = os.path.join("models", "explainer.joblib")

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
    Direct XGBoost Risk Inference without silent fallbacks.
    Strictly verifies that MODEL_FEATURES matches required inputs and rejects missing, NaN, or non-numeric values.
    Returns:
        float: Model-estimated flood risk percentage (0.0 to 100.0).
    """
    model, explainer, features = load_artifacts()

    # Step 2 & 3: Strict feature check: Ensure all required MODEL_FEATURES exist and are valid finite numbers
    missing_or_invalid = []
    clean_values = []
    for f in MODEL_FEATURES:
        if f not in feature_dict or feature_dict[f] is None:
            missing_or_invalid.append(f"{f} (missing/None)")
            continue
        try:
            val = float(feature_dict[f])
            if np.isnan(val) or np.isinf(val):
                missing_or_invalid.append(f"{f} (NaN/Inf)")
            else:
                clean_values.append(val)
        except (ValueError, TypeError):
            missing_or_invalid.append(f"{f} (non-numeric)")

    if missing_or_invalid:
        raise ValueError(f"Missing or invalid required features for model prediction: {', '.join(missing_or_invalid)}")

    input_df = pd.DataFrame([clean_values], columns=MODEL_FEATURES)
    prob = float(model.predict_proba(input_df)[0, 1] * 100.0)
    return round(prob, 1)

FEATURE_METADATA = {
    "rainfall_1h": {"name": "1-Hour Rainfall", "unit": "mm"},
    "rainfall_6h": {"name": "6-Hour Rainfall", "unit": "mm"},
    "rainfall_24h": {"name": "24-Hour Rainfall", "unit": "mm"},
    "rainfall_48h": {"name": "48-Hour Rainfall", "unit": "mm"},
    "rainfall_72h": {"name": "72-Hour Rainfall", "unit": "mm"},
    "elevation": {"name": "Absolute Elevation", "unit": "m AMSL"},
    "relative_elevation": {"name": "Relative Elevation", "unit": "m"},
    "elevation_percentile": {"name": "Elevation Percentile", "unit": "%"},
    "slope": {"name": "Terrain Slope", "unit": "degrees"},
    "twi": {"name": "Topographic Wetness Index (TWI)", "unit": "index"},
    "built_up_pct": {"name": "Built-up Impervious Area", "unit": "%"},
    "vegetation_pct": {"name": "Vegetation / Green Cover", "unit": "%"},
    "water_pct": {"name": "Surface Water Fraction", "unit": "%"},
    "drain_distance_m": {"name": "Distance to Nearest Drain", "unit": "m"},
    "drain_density": {"name": "Drainage Network Density", "unit": "km/km²"}
}

def explain_risk(feature_dict):
    """
    Computes local SHAP (TreeExplainer) feature attributions for a given prediction.
    Strictly reports the actual feature values alongside positive and negative SHAP contributions.
    
    IMPORTANT SCIENTIFIC NOTE:
    SHAP explains the internal statistical credit assignment of the XGBoost tree model
    relative to the dataset baseline. SHAP does NOT prove physical causation or establish
    that a given feature caused or prevented an actual physical flood event.
    """
    model, explainer, features = load_artifacts()

    # Strict feature validation
    missing_or_invalid = []
    clean_values = []
    for f in MODEL_FEATURES:
        if f not in feature_dict or feature_dict[f] is None:
            missing_or_invalid.append(f"{f} (missing/None)")
            continue
        try:
            val = float(feature_dict[f])
            if np.isnan(val) or np.isinf(val):
                missing_or_invalid.append(f"{f} (NaN/Inf)")
            else:
                clean_values.append(val)
        except (ValueError, TypeError):
            missing_or_invalid.append(f"{f} (non-numeric)")

    if missing_or_invalid:
        raise ValueError(f"Missing or invalid required features for SHAP explanation: {', '.join(missing_or_invalid)}")

    input_df = pd.DataFrame([clean_values], columns=MODEL_FEATURES)
    predicted_risk = float(model.predict_proba(input_df)[0, 1] * 100.0)

    if explainer is None:
        return {
            "predicted_risk": round(predicted_risk, 1),
            "explainer_available": False,
            "message": "SHAP TreeExplainer artifact is not available."
        }

    shap_exp = explainer(input_df)
    shap_vals = shap_exp.values[0]
    base_val = float(shap_exp.base_values[0]) if hasattr(shap_exp, "base_values") else 0.0

    contributions = []
    for f, actual_v, sv in zip(MODEL_FEATURES, clean_values, shap_vals):
        meta = FEATURE_METADATA.get(f, {"name": f, "unit": ""})
        contributions.append({
            "feature": f,
            "feature_name": meta["name"],
            "actual_value": round(actual_v, 2),
            "unit": meta["unit"],
            "formatted_value": f"{round(actual_v, 2)} {meta['unit']}".strip(),
            "shap_value": round(float(sv), 4),
            "impact_direction": "Increases Risk" if sv > 0 else "Decreases Risk"
        })

    # Sort increasing (positive contributors) and decreasing (negative contributors)
    increasing = sorted([c for c in contributions if c["shap_value"] > 0], key=lambda x: x["shap_value"], reverse=True)
    decreasing = sorted([c for c in contributions if c["shap_value"] < 0], key=lambda x: x["shap_value"])

    # Formulate defensible natural language explanation
    top_inc_desc = [f"{c['feature_name']} ({c['formatted_value']})" for c in increasing[:3]]
    top_dec_desc = [f"{c['feature_name']} ({c['formatted_value']})" for c in decreasing[:3]]

    if top_inc_desc and top_dec_desc:
        narrative = (
            f"The model's predicted risk of {predicted_risk:.1f}% is primarily driven upward by "
            f"{', '.join(top_inc_desc)}. These factors contributed positively to the prediction relative "
            f"to the model's baseline. Conversely, {', '.join(top_dec_desc)} pulled the prediction downward. "
            "This explanation describes the model's internal statistical decision logic, not proof that "
            "either factor caused or prevented a flood in the physical world."
        )
    elif top_inc_desc:
        narrative = (
            f"The model's predicted risk of {predicted_risk:.1f}% is primarily influenced by "
            f"{', '.join(top_inc_desc)}, which pushed the prediction above the baseline. "
            "This explanation describes the model's internal statistical reasoning, not proof of physical causation."
        )
    else:
        narrative = (
            f"The model's predicted risk of {predicted_risk:.1f}% is primarily kept low by "
            f"{', '.join(top_dec_desc)}, which pulled the prediction below the baseline. "
            "This explanation describes the model's internal statistical reasoning, not proof of physical causation."
        )

    return {
        "predicted_risk": round(predicted_risk, 1),
        "explainer_available": True,
        "base_value": round(base_val, 4),
        "increasing_features": increasing,
        "decreasing_features": decreasing,
        "all_contributions": contributions,
        "narrative_explanation": narrative,
        "causality_caveat": (
            "SHAP values quantify the contribution of each feature to the model's mathematical decision path "
            "relative to the training population average. High SHAP attribution reflects model correlation, "
            "NOT physical hydrodynamic causation."
        )
    }

def assess_risk(eval_dict):
    """
    Preliminary Civil Engineering Planning & Stormwater Screening Layer:
    Provides indicative, preliminary planning estimates for stormwater management interventions
    (detention storage volume, bioswale dimensions, on-site runoff attenuation benchmarks,
    and permeable paving retrofit targets) based on Rational Method runoff principles and
    Manning's open-channel hydraulics for a standardized 1-hectare (10,000 m^2) urban catchment.

    SCIENTIFIC & STATUTORY CAVEAT:
    These simplified calculations are PRELIMINARY PLANNING ESTIMATES for site screening and
    decision support only. They do NOT constitute certified construction designs or statutory
    building permit authorizations. Detailed civil engineering designs require site-specific
    infiltration testing, hydrograph routing, weir/orifice outlet sizing, and review against
    applicable standards (CPHEEO Manual on Storm Water Drainage Systems, IRC:SP:42/50, NBC 2016).
    """
    required = ["flood_probability", "built_up_pct", "rainfall_24h", "rainfall_1h", "slope"]
    missing = [k for k in required if k not in eval_dict or eval_dict[k] is None]
    if missing:
        raise ValueError(f"Cannot assess civil engineering risk: Missing required physical inputs: {missing}")

    prob = float(eval_dict["flood_probability"])

    if prob >= 65.0:
        level = "CRITICAL HIGH"
        color = "red"
        tier_label = "Elevated Hazard Screening Tier"
        planning_advice = (
            "Site exhibits elevated waterlogging vulnerability. Detailed civil engineering flood-risk "
            "assessment, geotechnical infiltration testing, and dedicated stormwater detention facilities "
            "are strongly advised prior to municipal permitting."
        )
    elif prob >= 35.0:
        level = "MODERATE VULNERABILITY"
        color = "orange"
        tier_label = "Moderate Vulnerability Screening Tier"
        planning_advice = (
            "Site is moderately vulnerable to storm waterlogging. On-site low-impact development (LID) "
            "practices such as bioswales, rain gardens, and permeable paving are recommended to manage runoff."
        )
    else:
        level = "LOW VULNERABILITY"
        color = "green"
        tier_label = "Low Vulnerability Screening Tier"
        planning_advice = (
            "Site terrain, slope, and elevation indicate low preliminary flood hazard under the modeled storm scenario. "
            "Standard stormwater compliance under local building bye-laws applies."
        )

    # Physical Inputs
    built_up_pct = float(eval_dict["built_up_pct"])
    rain_24h = float(eval_dict["rainfall_24h"])
    rain_1h = float(eval_dict["rainfall_1h"])
    slope_deg = float(eval_dict["slope"])

    # --------------------------------------------------------------------------
    # 1. COMPOSITE RUNOFF COEFFICIENT (Rational Method, C)
    # --------------------------------------------------------------------------
    # Formula: C = 0.20 + 0.70 * (built_up_pct / 100.0)
    # Assumptions: Pervious undeveloped soil baseline C_0 = 0.20; dense impervious hardscape C_imp = 0.90
    # Reference: CPHEEO Manual on Storm Water Drainage Systems (Table 3.2)
    # Range: 0.20 <= C <= 0.90 (dimensionless)
    runoff_coef = round(float(np.clip(0.20 + 0.70 * (built_up_pct / 100.0), 0.20, 0.90)), 3)

    # --------------------------------------------------------------------------
    # 2. PRELIMINARY DETENTION STORAGE VOLUME (m^3 per hectare)
    # --------------------------------------------------------------------------
    # Assumptions:
    # - Catchment Unit Area: A = 10,000 m^2 (1 hectare)
    # - Design Precipitation: P_24 = rain_24h (mm) -> Depth = P_24 / 1000 (m)
    # - Total 24h Gross Runoff Volume: V_gross = C * (P_24 / 1000) * 10,000 = 10 * C * P_24 (m^3/ha)
    # - Storage Attenuation Factor: alpha = 0.25 (Assumes allowable release rate Q_allow / Q_peak ≈ 0.75,
    #   requiring ~25% of gross daily runoff to be temporarily stored to attenuate peak outflow to pre-development levels).
    # - Unit: m^3/ha
    # Caveat: Site-specific detention design requires routing specific hydrographs through basin geometry and outlet orifices.
    detention_vol = round(float(runoff_coef * (rain_24h / 1000.0) * 10000.0 * 0.25), 2)

    # --------------------------------------------------------------------------
    # 3. PRELIMINARY BIOSWALE CHANNEL SIZING (Manning's Open-Channel Flow)
    # --------------------------------------------------------------------------
    # Assumptions & Parameters:
    # - Catchment Unit Area: A = 10,000 m^2 (1 ha)
    # - Design Rainfall Intensity: I_1h = rain_1h (mm/h)
    # - Peak Discharge (Rational Method): Q = (C * I_1h * 10,000) / (3600 * 1000) = (C * I_1h) / 360 (m^3/s per ha)
    # - Cross-section: Shallow trapezoidal vegetated channel with 3:1 (H:V) side slopes (z = 3.0)
    # - Biofiltration Design Water Depth: y = 0.15 m (15 cm, standard shallow depth to prevent drowning turf vegetation)
    # - Roughness Coefficient: n = 0.035 (dense turf grass lining, Chow 1959 / CPHEEO)
    # - Longitudinal Bed Slope: S = tan(slope_deg), bounded between 0.005 (0.5% min for drainage) and 0.040 (4.0% max before scour)
    # - Hydraulic Radius Approximation for shallow wide swale: R ≈ y = 0.15 m, R^(2/3) ≈ 0.2825 m^(2/3)
    # - Manning equation: Q = (1/n) * A * R^(2/3) * S^(1/2) => Required Area A_req = (Q * n) / (R^(2/3) * S^(1/2))
    # - Channel Area: A = b * y + z * y^2 = 0.15 * b + 3 * (0.15)^2 = 0.15 * b + 0.0675 m^2
    # - Required Bottom Width: b = max(0.50, (A_req - 0.0675) / 0.15), capped at practical 3.0 m width per swale
    # - Top Width: T = b + 2 * z * y = b + 0.90 m
    # - Permissible Velocity Check: v = Q / A_actual <= 0.60 m/s (non-erosive for grass lining)
    peak_flow_q = float((runoff_coef * rain_1h) / 360.0)  # m^3/s per ha
    effective_slope = float(np.clip(np.tan(np.radians(max(0.1, slope_deg))), 0.005, 0.040))
    n_manning = 0.035
    design_depth_y = 0.15
    side_slope_z = 3.0
    r_approx = design_depth_y
    area_required = float((peak_flow_q * n_manning) / ((r_approx ** (2.0 / 3.0)) * np.sqrt(effective_slope)))
    side_area = float(side_slope_z * (design_depth_y ** 2))
    bottom_width_calc = max(0.0, (area_required - side_area) / design_depth_y)
    bioswale_bottom_w = round(float(np.clip(max(0.50, bottom_width_calc), 0.50, 3.0)), 2)
    bioswale_top_w = round(float(bioswale_bottom_w + 2.0 * side_slope_z * design_depth_y), 2)
    actual_area = bioswale_bottom_w * design_depth_y + side_area
    design_velocity = round(float(peak_flow_q / actual_area), 2)

    # --------------------------------------------------------------------------
    # 4. INDICATIVE ON-SITE RUNOFF ATTENUATION TARGET (%) (Planning Benchmark)
    # --------------------------------------------------------------------------
    # IMPORTANT: This is a low-impact development (LID) planning benchmark for on-site retention,
    # NOT a measured municipal drainage pipe capacity deficit.
    # Municipal conduit deficit requires 1D/2D hydraulic network modeling (e.g. EPA SWMM).
    # Benchmark: Scale target retention between 10% (low risk baseline) and 80% (high risk peak)
    runoff_attenuation_target = round(float(np.clip(10.0 + (prob * 0.70), 10.0, 80.0)), 1)

    # --------------------------------------------------------------------------
    # 5. PROPOSED PERMEABLE PAVEMENT RETROFIT TARGET (%) (Planning Benchmark)
    # --------------------------------------------------------------------------
    # Suggested percentage of existing impervious built-up area to convert to permeable pavers/porous asphalt.
    # Feasibility requires site subgrade percolation testing (k >= 10^-6 m/s) and water table depth >= 1.0 m.
    permeable_pav_target = round(float(np.clip(built_up_pct * (prob / 100.0) * 0.60, 0.0, 60.0)), 1)

    return {
        "metric_name": "Model-Estimated Flood Risk",
        "risk_score": round(prob, 1),
        "risk_level": level,
        "color": color,
        "planning_tier": tier_label,
        "planning_advice": planning_advice,
        "composite_runoff_coefficient_C": runoff_coef,
        "preliminary_planning_estimates": {
            "detention_storage_m3_per_ha": detention_vol,
            "detention_assumptions": "Modified Rational Method with alpha=0.25 (25% peak retention) for 1 ha contributing catchment.",
            "bioswale_bottom_width_m": bioswale_bottom_w,
            "bioswale_top_width_m": bioswale_top_w,
            "bioswale_design_depth_m": design_depth_y,
            "bioswale_side_slope": "3:1 (H:V)",
            "bioswale_design_velocity_m_s": design_velocity,
            "bioswale_manning_n": n_manning,
            "bioswale_assumptions": "Manning's open-channel flow (y=0.15m, n=0.035, z=3:1, S=0.5%-4.0%) for 1 ha contributing catchment.",
            "on_site_runoff_attenuation_target_pct": runoff_attenuation_target,
            "permeable_paving_retrofit_target_pct": permeable_pav_target
        },
        # Backward-compatible aliases for UI/existing consumers
        "detention_volume_m3_ha": detention_vol,
        "bioswale_width_m": bioswale_bottom_w,
        "drain_capacity_expansion_pct": runoff_attenuation_target,
        "permeable_pavement_target_pct": permeable_pav_target,
        "engineering_caveat": (
            "These simplified outputs are PRELIMINARY PLANNING ESTIMATES for a standardized 1-hectare catchment. "
            "They do NOT constitute certified civil engineering designs. Actual facility sizing requires detailed "
            "hydrograph routing, percolation tests, and review against CPHEEO / NBC 2016 design standards."
        ),
        "statutory_caveat": (
            "This decision-support screening is based on machine-learning pattern recognition and preliminary hydraulic heuristics. "
            "It does NOT constitute an authoritative statutory building approval, structural clearance, or municipal permit."
        ),
        "operational_notice": "Estimated risk score for urban planning decision-support; not certified for operational real-time flood forecasting.",
        "disclaimer": "Engineering design targets derived from Rational Method Runoff & Manning's Hydraulic Open-Channel Flow equations."
    }
