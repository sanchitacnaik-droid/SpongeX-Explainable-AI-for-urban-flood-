from datetime import datetime, timezone
from math import isfinite


SAFETY_THRESHOLDS = {
    "critical_probability_pct": 65.0,
    "elevated_probability_pct": 35.0,
    "high_24h_rainfall_mm": 100.0,
    "high_1h_rainfall_mm": 30.0,
    "high_forecast_24h_rainfall_mm": 50.0,
    "drain_review_distance_m": 300.0,
    "high_twi": 10.0,
    "high_built_up_pct": 60.0,
    "low_vegetation_pct": 30.0,
}

_PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def generate_recommendations(structured_input):
    """Build evidence-linked recommendations from model, scenario, and source data."""
    probability = _number(structured_input.get("flood_probability"))
    if probability is None:
        raise ValueError("A finite flood_probability from the existing model is required.")
    probability = min(100.0, max(0.0, probability))

    metrics = structured_input.get("physical_metrics") or {}
    scenario = structured_input.get("rainfall_scenario") or {}
    weather = structured_input.get("weather") or {}
    historical_event = structured_input.get("historical_flood_event")
    location = structured_input.get("location") or "Selected site"
    assessed_at = structured_input.get("assessed_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    risk_classification = structured_input.get("risk_classification")
    if not risk_classification:
        if probability >= SAFETY_THRESHOLDS["critical_probability_pct"]:
            risk_classification = "CRITICAL HIGH"
        elif probability >= SAFETY_THRESHOLDS["elevated_probability_pct"]:
            risk_classification = "MODERATE VULNERABILITY"
        else:
            risk_classification = "LOW VULNERABILITY"

    rainfall_1h = _number(scenario.get("rainfall_1h_mm"))
    rainfall_24h = _number(scenario.get("rainfall_24h_mm"))
    rainfall_72h = _number(scenario.get("rainfall_72h_mm"))
    current_rainfall = _number(weather.get("current_rainfall_mm"))
    forecast_rainfall = _number(weather.get("forecast_24h_rainfall_mm"))
    elevation = _number(metrics.get("elevation_m"))
    twi = _number(metrics.get("twi"))
    built_up = _number(metrics.get("built_up_pct"))
    vegetation = _number(metrics.get("vegetation_pct"))
    drain_distance = _number(metrics.get("drain_distance_m"))
    drain_density = _number(metrics.get("drain_density_km_per_km2"))
    sources = structured_input.get("sources") or {}

    recommendations = []
    seen_titles = set()

    def add(category, title, explanation, evidence, priority, action, source):
        if title in seen_titles:
            return
        seen_titles.add(title)
        recommendations.append({
            "category": category,
            "title": title,
            "explanation": explanation,
            "description": explanation,
            "evidence": evidence,
            "priority": priority,
            "action": action,
            "impact": action,
            "source": source,
            "assessed_at": assessed_at,
            "location": location,
        })

    scenario_evidence = []
    if rainfall_1h is not None:
        scenario_evidence.append(f"Selected model scenario: {rainfall_1h:.1f} mm / 1 hour")
    if rainfall_24h is not None:
        scenario_evidence.append(f"Selected model scenario: {rainfall_24h:.1f} mm / 24 hours")
    if rainfall_72h is not None:
        scenario_evidence.append(f"Selected model scenario: {rainfall_72h:.1f} mm / 72 hours")
    scenario_source = sources.get("rainfall_scenario", "User-selected rainfall scenario used by the flood model")

    if probability >= SAFETY_THRESHOLDS["critical_probability_pct"]:
        add(
            "Immediate Risk Alerts",
            "High modeled flood risk — follow local emergency guidance",
            "The existing flood model places this selected scenario in its highest risk band. This is a model assessment, not confirmation that flooding is occurring at the site.",
            [f"Flood probability: {probability:.1f}%", f"Model classification: {risk_classification}"] + scenario_evidence,
            "Critical",
            "Check official local alerts and evacuation instructions. Avoid floodwater and do not walk or drive through inundated roads; contact emergency services if in immediate danger.",
            sources.get("model", "Existing SpongeX flood prediction model"),
        )
    elif probability >= SAFETY_THRESHOLDS["elevated_probability_pct"]:
        add(
            "Immediate Risk Alerts",
            "Elevated modeled flood risk — prepare and monitor official alerts",
            "The model identifies elevated vulnerability for the selected rainfall scenario; it does not establish that a flood is happening now.",
            [f"Flood probability: {probability:.1f}%", f"Model classification: {risk_classification}"] + scenario_evidence,
            "High",
            "Review local authority alerts, keep access routes clear, and prepare a household or site response plan.",
            sources.get("model", "Existing SpongeX flood prediction model"),
        )

    planning_evidence = [f"Flood probability: {probability:.1f}%", f"Model classification: {risk_classification}"] + scenario_evidence
    if historical_event:
        planning_evidence.append(
            "Nearby recorded flood: {name} ({date}, about {distance:.0f} m away)".format(
                name=historical_event.get("location_name", "recorded site"),
                date=historical_event.get("event_date", "date unavailable"),
                distance=float(historical_event.get("distance_m", 0.0)),
            )
        )
    add(
        "Urban Planning",
        "Require a site-specific flood and drainage assessment before development decisions",
        "The model is a screening tool and cannot certify a parcel as safe or replace a surveyed flood study. The selected location and scenario should be checked against authoritative flood maps and site-level drainage capacity.",
        planning_evidence,
        "High" if probability >= SAFETY_THRESHOLDS["elevated_probability_pct"] or historical_event else "Medium",
        "Obtain a qualified local hydrology review, confirm statutory flood-zone constraints, and verify finished-floor levels and safe egress before permitting or construction.",
        sources.get("model", "Existing SpongeX model; professional site assessment required"),
    )
    
    drainage_evidence = []
    drainage_shap_evidence = [
        factor for factor in structured_input.get("shap_evidence", [])
        if factor.get("feature") in {"drain_distance_m", "drain_density"}
    ]
    
    drainage_evidence.extend(factor["evidence"] for factor in drainage_shap_evidence)
    if drain_distance is not None:
        drainage_evidence.append(f"Nearest mapped channel: {drain_distance:.1f} m")
    if drain_density is not None:
        drainage_evidence.append(f"Mapped drainage density: {drain_density:.2f} km/km²")
    if drain_distance is None or drain_density is None:
        add(
            "Drainage Improvements",
            "Verify local stormwater drainage capacity",
            "A complete, verified drainage distance and density are not available for this point, so the application cannot conclude that drainage is inadequate.",
            ["Drainage measurement unavailable; do not interpret missing mapped data as proof that no drain exists."],
            "High" if probability >= SAFETY_THRESHOLDS["elevated_probability_pct"] else "Medium",
            "Request a field survey of inlets, channels, culverts, outfalls, and blockage condition before selecting infrastructure works.",
            sources.get("drainage", "Drainage service returned no verified measurement"),
        )
    elif (
        drain_distance >= SAFETY_THRESHOLDS["drain_review_distance_m"]
        or drain_density <= 0.5
        or bool(drainage_shap_evidence)
    ):
        drainage_evidence.extend(scenario_evidence)
        add(
            "Drainage Improvements",
            "Assess conveyance and on-site stormwater storage",
            "The mapped channel proximity or drainage density indicates that a site-level capacity check is warranted; distance alone does not establish hydraulic capacity.",
            drainage_evidence,
            "High" if probability >= SAFETY_THRESHOLDS["elevated_probability_pct"] else "Medium",
            "Survey flow paths and downstream capacity, clear verified blockages, and evaluate distributed detention or conveyance upgrades using local design-storm criteria.",
            sources.get("drainage", "Mapped drainage service"),
        )

    green_evidence = []
    if built_up is not None:
        green_evidence.append(f"Built-up cover: {built_up:.1f}%")
    if vegetation is not None:
        green_evidence.append(f"Vegetation cover: {vegetation:.1f}%")
    if twi is not None:
        green_evidence.append(f"Topographic Wetness Index: {twi:.2f}")
    if elevation is not None:
        green_evidence.append(f"Elevation: {elevation:.1f} m")
    green_shap_evidence = [
        factor for factor in structured_input.get("shap_evidence", [])
        if factor.get("feature") in {"built_up_pct", "vegetation_pct", "water_pct", "twi", "elevation"}
    ]
    green_evidence.extend(factor["evidence"] for factor in green_shap_evidence)
    green_condition = (
        (built_up is not None and built_up >= SAFETY_THRESHOLDS["high_built_up_pct"])
        or (vegetation is not None and vegetation < SAFETY_THRESHOLDS["low_vegetation_pct"])
        or (twi is not None and twi >= SAFETY_THRESHOLDS["high_twi"])
        or bool(green_shap_evidence)
    )
    if green_condition:
        green_source = sources.get("land_cover", "Available land-cover service data")
        if twi is not None and twi >= SAFETY_THRESHOLDS["high_twi"]:
            green_source = sources.get("terrain", green_source)
        add(
            "Nature-Based Solutions",
            "Evaluate green infrastructure along verified runoff pathways",
            "Available site indicators or model contributions support assessing infiltration and temporary storage. Final locations and dimensions require soil, utility, and engineering checks.",
            green_evidence + scenario_evidence,
            "High" if probability >= SAFETY_THRESHOLDS["elevated_probability_pct"] else "Medium",
            "Assess rain gardens, bioswales, permeable surfaces, and protection of natural drainage corridors; prioritize locations confirmed by a site survey.",
            green_source,
        )

    if rainfall_24h is not None and rainfall_24h >= SAFETY_THRESHOLDS["high_24h_rainfall_mm"]:
        add(
            "Preventive Measures",
            "Prepare for the selected heavy-rainfall scenario",
            "The rainfall amount is a user-selected model scenario, not a live rainfall observation or forecast.",
            scenario_evidence,
            "High" if probability >= SAFETY_THRESHOLDS["elevated_probability_pct"] else "Medium",
            "Use local forecasts and official alerts for operational decisions; check site drains and protect equipment or materials in low areas before the scenario occurs.",
            scenario_source,
        )

    if current_rainfall is not None or forecast_rainfall is not None:
        weather_evidence = []
        if current_rainfall is not None:
            weather_evidence.append(f"Open-Meteo current precipitation: {current_rainfall:.1f} mm")
        if forecast_rainfall is not None:
            weather_evidence.append(f"Open-Meteo next-24-hour forecast precipitation: {forecast_rainfall:.1f} mm")
        if weather.get("observed_at"):
            weather_evidence.append(f"Weather data time: {weather['observed_at']}")
        if (
            forecast_rainfall is not None
            and forecast_rainfall >= SAFETY_THRESHOLDS["high_forecast_24h_rainfall_mm"]
        ):
            add(
                "Preventive Measures",
                "Elevated forecast rainfall — monitor official warnings",
                "The available weather forecast indicates substantial precipitation for the next 24 hours. Forecasts can change and are not a verified flood warning.",
                weather_evidence,
                "High" if probability >= SAFETY_THRESHOLDS["elevated_probability_pct"] else "Medium",
                "Check current local-authority alerts and site procedures, and make sure drains and safe access routes are ready.",
                sources.get("weather", "Open-Meteo forecast API"),
            )
        elif (
            forecast_rainfall is not None
            and forecast_rainfall > 0.0
        ):
            add(
                "Preventive Measures",
                "Review the current rainfall forecast",
                "Precipitation is forecast in the next 24 hours; this is a weather forecast, not a flood alert.",
                weather_evidence,
                "Medium",
                "Review the forecast and local alerts again before outdoor work or other weather-sensitive activity.",
                sources.get("weather", "Open-Meteo forecast API"),
            )

    for factor in structured_input.get("protective_shap_evidence", []):
        if factor.get("feature") not in {"vegetation_pct", "water_pct"}:
            continue
        add(
            "Nature-Based Solutions",
            f"Preserve the modeled protective factor: {factor['feature'].replace('_', ' ')}",
            "The local SHAP explanation assigns this model input a risk-reducing contribution. This describes the model, not a measured intervention effect.",
            [factor["evidence"]],
            "Low",
            "Avoid removing the corresponding existing natural feature without a site-specific impact assessment.",
            sources.get("model", "Existing SpongeX local SHAP explanation"),
        )

    if twi is not None and twi >= SAFETY_THRESHOLDS["high_twi"]:
        add(
            "Nature-Based Solutions",
            "Assess temporary storage along terrain wetness pathways",
            "The available Topographic Wetness Index indicates potential terrain-driven moisture accumulation; it does not confirm standing water or a flood event.",
            [f"Topographic Wetness Index: {twi:.2f}"] + (
                [f"Elevation: {elevation:.1f} m"] if elevation is not None else []
            ) + scenario_evidence,
            "High" if probability >= SAFETY_THRESHOLDS["elevated_probability_pct"] else "Medium",
            "Field-check topography and safe overflow routes, then assess distributed retention or restoration of natural storage areas with local engineering review.",
            sources.get("terrain", "Terrain service"),
        )

    recommendations.sort(key=lambda item: (_PRIORITY_ORDER[item["priority"]], item["category"], item["title"]))
    return recommendations


def generate_ai_recommendations(structured_input):
    """Backward-compatible name for the deterministic, evidence-grounded engine."""
    return generate_recommendations(structured_input)
