import numpy as np

def generate_ai_recommendations(structured_input):
    """
    LAYER 3 — DYNAMIC AI RECOMMENDATION ENGINE
    Generates context-aware, factor-driven urban flood mitigation interventions based on:
    1. Predicted Flood Probability (%)
    2. Top SHAP Risk Factors (+ log-odds)
    3. Top SHAP Protective Factors (- log-odds)
    4. Site Physical Metrics (Elevation, Slope, Built-up %, Vegetation %, Drainage Distance)
    
    Returns structured list of interventions with titles, descriptions, and expected impact metrics.
    """
    prob = float(structured_input.get("flood_probability", 0.0))
    risk_factors = structured_input.get("top_risk_factors", [])
    protective_factors = structured_input.get("protective_factors", [])
    metrics = structured_input.get("physical_metrics", {})

    built_up = float(metrics.get("built_up_pct", 50.0))
    vegetation = float(metrics.get("vegetation_pct", 20.0))
    twi = float(metrics.get("twi", 7.5))
    drain_dist = float(metrics.get("drain_distance_m", 250.0))
    elevation = float(metrics.get("elevation", 10.0))
    slope = float(metrics.get("slope", 1.0))

    # Extract risk feature names
    risk_feature_names = [rf["feature"] for rf in risk_factors]

    recommendations = []

    # 1. Pervious Surface & Permeable Paving (Triggered by high built-up surface or positive built_up SHAP impact)
    if "built_up_pct" in risk_feature_names or built_up >= 55.0:
        target_perm = round(built_up * (prob / 100.0) * 0.75, 1)
        recommendations.append({
            "category": "Pervious Surface Conversion",
            "title": "Permeable Pavement & Porous Asphalt Retrofitting",
            "description": f"Replace {target_perm}% of impervious concrete/asphalt with porous interlocking concrete pavers (PICP) to restore natural soil infiltration.",
            "impact": f"Target Conversion: {target_perm}% of site built-up area",
            "priority": "High" if prob >= 50.0 else "Medium"
        })

    # 2. Nature-Based Solutions & Green Sponge Cover (Triggered by low vegetation or positive twi/elevation SHAP impact)
    if "vegetation_pct" in risk_feature_names or "twi" in risk_feature_names or vegetation < 30.0:
        target_green = round(max(15.0, (50.0 - vegetation) * (prob / 100.0) + 10.0), 1)
        recommendations.append({
            "category": "Nature-Based Solutions (NBS)",
            "title": "Bioswales, Rain Gardens & Micro-Sponge Parks",
            "description": f"Construct vegetated bio-retention swales along runoff flow pathways. Expand urban tree canopy to achieve {target_green}% total green cover.",
            "impact": f"Target Green Cover Expansion: +{target_green}%",
            "priority": "High" if prob >= 65.0 else "Medium"
        })

    # 3. Stormwater Drainage Expansion (Triggered by poor drain proximity or high TWI)
    if "drain_distance_m" in risk_feature_names or drain_dist > 300.0 or "drain_density" in risk_feature_names:
        exp_target = round(max(15.0, (drain_dist / 10.0) * (prob / 100.0)), 1)
        recommendations.append({
            "category": "Hydraulic Drainage Infrastructure",
            "title": "Underground Stormwater Channel Augmentation",
            "description": f"Nearest major drain is {drain_dist:.1f} m away. Expand secondary subterranean stormwater collector channels to connect site to main drainage outfall.",
            "impact": f"Recommended Capacity Expansion: +{exp_target}%",
            "priority": "High" if drain_dist > 500.0 else "Medium"
        })

    # 4. Low-Elevation Retention & Attenuation Ponds (Triggered by low elevation / high wetness index)
    if elevation < 20.0 or twi > 10.0 or "elevation" in risk_feature_names:
        # Rational runoff detention volume formula
        c_runoff = 0.20 + 0.70 * (built_up / 100.0)
        det_vol = round(c_runoff * 0.12 * 10000.0 * 0.25, 1)  # m^3/ha for 120mm storm event
        recommendations.append({
            "category": "Retention & Attenuation Ponds",
            "title": "Low-Lying Detention Storage Basin & Subsurface Cisterns",
            "description": f"Site is located in a low-elevation terrain basin (Elev: {elevation:.1f} m, TWI: {twi:.2f}). Implement on-site underground retention tanks to store peak runoff.",
            "impact": f"Required Detention Storage Capacity: {det_vol} m³/ha",
            "priority": "Critical" if prob >= 65.0 else "High"
        })

    # 5. Protective Green Buffer Enhancement (If protective factors exist)
    if protective_factors:
        top_prot = protective_factors[0]
        recommendations.append({
            "category": "Ecosystem Protection",
            "title": f"Protect & Expand Existing {top_prot['feature'].replace('_', ' ').title()}",
            "description": f"Preserve the current {top_prot['feature'].replace('_', ' ')} which is actively mitigating flood risk (SHAP impact: {top_prot['shap_value']:.4f}). Enforce buffer zone protection.",
            "impact": "Risk Reduction Preservation",
            "priority": "Low"
        })

    return recommendations
