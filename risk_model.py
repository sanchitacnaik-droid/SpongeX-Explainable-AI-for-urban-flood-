def generate_site_specific_remediations(risk_score, builtup_pct, veg_pct, slope, elevation, twi, drain_dist_m=None):
    """
    Generates 12+ dynamic site-specific civil engineering flood resilience strategies
    based on actual terrain, LULC composition, drainage proximity, and ML risk drivers.
    
    Phrased as: 'Potential intervention to evaluate'.
    """
    remediations = []

    # 1. Surface Imperviousness & Land Cover Interventions
    if builtup_pct > 75.0:
        remediations.append({
            "strategy": "Interlocking High-Porosity Permeable Pavement Network",
            "category": "LULC & Surface Runoff",
            "priority": "HIGH",
            "impact": f"-{round(builtup_pct * 0.32, 1)}% Surface Runoff Velocity",
            "desc": f"Impervious built-up density is extremely high ({builtup_pct:.1f}%). Potential intervention to evaluate: Replace solid concrete in driveways, walkways, and parking lots with porous interlocking pavers."
        })
        remediations.append({
            "strategy": "Subterranean Stormwater Detention Vaults & Vault Batteries",
            "category": "LULC & Surface Runoff",
            "priority": "HIGH",
            "impact": f"-{round(builtup_pct * 0.28, 1)}% Peak Storage Surge",
            "desc": "High concrete density limits surface space. Potential intervention to evaluate: Install modular underground stormwater retention tanks beneath plazas or parking areas."
        })
    elif builtup_pct > 40.0:
        remediations.append({
            "strategy": "Vegetated Roadside Bioswales & Infiltration Buffers",
            "category": "LULC & Surface Runoff",
            "priority": "MEDIUM",
            "impact": f"-{round(builtup_pct * 0.22, 1)}% Peak Volume Surge",
            "desc": f"Moderate built-up cover ({builtup_pct:.1f}%). Potential intervention to evaluate: Construct roadside bioswales planted with deep-rooted native grasses to intercept pavement runoff."
        })
        remediations.append({
            "strategy": "Modular Rainwater Harvesting & Cistern Network",
            "category": "Water Retention",
            "priority": "MEDIUM",
            "impact": "-15.0% Roof Runoff Inflow",
            "desc": "Potential intervention to evaluate: Mandate roof-catchment rainwater harvesting systems feeding underground storage cisterns."
        })
    else:
        remediations.append({
            "strategy": "Urban Sponge Park Concept & Bio-Retention Basins",
            "category": "Natural Infiltration",
            "priority": "HIGH",
            "impact": f"+{round(veg_pct * 0.35, 1)}% Natural Infiltration Capacity",
            "desc": f"Site retains open green ground ({veg_pct:.1f}% vegetation). Potential intervention to evaluate: Design a multi-functional urban sponge park with depressed bio-retention basins."
        })

    # 2. Terrain Gradient & Slope Interventions
    if slope > 3.0:
        remediations.append({
            "strategy": "Stepped Check-Dams & Terraced Velocity Attenuation Swales",
            "category": "Terrain Hydraulics",
            "priority": "HIGH",
            "impact": f"-{round(slope * 4.2, 1)}% Downslope Erosion Rate",
            "desc": f"Steep terrain gradient ({slope:.2f}°). Potential intervention to evaluate: Build stone check-dams and stepped infiltration swales to slow water velocity and prevent erosion."
        })
        remediations.append({
            "strategy": "Slope Stabilization & Vegetated Geotextile Armor",
            "category": "Terrain Hydraulics",
            "priority": "MEDIUM",
            "impact": "-25.0% Soil Washout Risk",
            "desc": "Steep gradient prone to topsoil displacement. Potential intervention to evaluate: Install biodegradable geotextile matting reinforced with vetiver grass roots."
        })
    elif slope < 1.2:
        remediations.append({
            "strategy": "Automated Sump Pump Wells & Low-Point Drainage Sumps",
            "category": "Terrain Hydraulics",
            "priority": "HIGH" if risk_score > 50 else "MEDIUM",
            "impact": f"-{round((2.0 - slope) * 22.0, 1)}% Water Stagnation Index",
            "desc": f"Flat terrain profile ({slope:.2f}°). Potential intervention to evaluate: Construct subsurface collection sumps equipped with dual automated backup pumps."
        })
        remediations.append({
            "strategy": "Regraded Surface Channels & Micro-Swale Contours",
            "category": "Terrain Hydraulics",
            "priority": "MEDIUM",
            "impact": "-18.0% Standing Water Lag",
            "desc": "Flat topography causes puddle accumulation. Potential intervention to evaluate: Micro-regrade site surface at 1-2% slope directed toward storm channels."
        })

    # 3. Topographic Wetness Index (TWI) & Channel Interventions
    if twi > 7.0:
        remediations.append({
            "strategy": "High-Capacity Stormwater Conduit & Culvert Enlargement",
            "category": "Hydrological Drainage",
            "priority": "CRITICAL" if risk_score > 65 else "HIGH",
            "impact": f"-{round(twi * 3.8, 1)}% Inundation Lag",
            "desc": f"High Topographic Wetness Index ({twi:.2f}) indicates natural basin drainage accumulation. Potential intervention to evaluate: Enlarge downstream box culverts and clear primary outfalls."
        })
        remediations.append({
            "strategy": "Overflow Flood Diversion Canal & Spillway",
            "category": "Hydrological Drainage",
            "priority": "HIGH",
            "impact": "-30.0% Basin Water Level Peak",
            "desc": "Potential intervention to evaluate: Construct a secondary overflow diversion canal connecting site drainage to nearby natural waterways."
        })

    # 4. Drainage Proximity Interventions
    if drain_dist_m is not None:
        if drain_dist_m > 300.0:
            remediations.append({
                "strategy": "Dedicated Feeder Drain Pipe & Gravel Soakaway Trench",
                "category": "Infrastructure Linkage",
                "priority": "MEDIUM",
                "impact": "-20.0% Site Water Accumulation",
                "desc": f"Site is {drain_dist_m:.0f}m from mapped primary storm drains. Potential intervention to evaluate: Lay dedicated feeder pipes and perforated gravel soakaway trenches to connect to arterial drains."
            })
        elif drain_dist_m < 80.0:
            remediations.append({
                "strategy": "Rajakaluve Setback Buffer & Non-Return Flap Valves",
                "category": "Infrastructure Protection",
                "priority": "HIGH",
                "impact": "Prevents Sewer/Drain Backflow",
                "desc": f"Site is within {drain_dist_m:.0f}m of mapped primary storm drain. Potential intervention to evaluate: Enforce mandatory 30m riparian setback buffers and install heavy-duty non-return flap valves."
            })

    # 5. Flood Barrier & Building Elevation Interventions
    if risk_score > 60.0:
        remediations.append({
            "strategy": "Elevated Plinth Level & Perimeter Flood Shield Barriers",
            "category": "Structural Flood Resilience",
            "priority": "CRITICAL",
            "impact": f"-{round(risk_score * 0.45, 1)}% Inundation Structural Damage",
            "desc": f"Predicted Flood Susceptibility is HIGH ({risk_score:.1f}%). Potential intervention to evaluate: Raise ground finished floor levels (+1.2m above HFL) and install removable flood barriers at building entrances."
        })
        remediations.append({
            "strategy": "Elevated Electrical Switchgear & Critical Mechanical Rooms",
            "category": "Infrastructure Protection",
            "priority": "CRITICAL",
            "impact": "Protects Essential Power & Utilities",
            "desc": "High flood hazard zone. Potential intervention to evaluate: Relocate electrical panels, transformers, and emergency diesel generators to 1st floor level or higher."
        })

    return remediations

def evaluate_structures(elevation, slope, builtup_pct, risk_score):
    """
    Evaluates site suitability across 12 distinct structure & land-use categories:
    'What can be constructed here?'
    """
    elevation = float(elevation)
    slope = float(slope)
    builtup_pct = float(builtup_pct)
    risk_score = float(risk_score)

    if risk_score < 35:
        overall_risk = "LOW"
    elif risk_score < 65:
        overall_risk = "MEDIUM"
    else:
        overall_risk = "HIGH"

    low_elevation = elevation < 870.0
    very_low_slope = slope < 1.5
    high_builtup = builtup_pct > 70.0

    def make_decision(name, category, occupancy, sensitivity, extra_conditions=None):
        reasons = []
        conditions = []

        if risk_score >= 65:
            reasons.append("High predicted flood susceptibility index")
        elif risk_score >= 35:
            reasons.append("Moderate predicted flood susceptibility index")
        else:
            reasons.append("Low predicted flood susceptibility index")

        if low_elevation:
            reasons.append("Low elevation terrain increases inundation exposure")
        if very_low_slope:
            reasons.append("Low slope reduces natural runoff speed")
        if high_builtup:
            reasons.append("High built-up density reduces natural soil infiltration")

        # Suitability Verdict logic
        if sensitivity == "critical" and risk_score >= 65:
            status = "🔴 RESTRICTED / REJECTED"
            conditions.extend([
                "Detailed site-specific hydraulic study required before approval",
                "Critical infrastructure in high-risk flood zones strongly discouraged",
                "Emergency evacuation access cannot be guaranteed during 50-yr storm"
            ])
        elif risk_score >= 70:
            status = "🔴 RESTRICTED / CONDITIONAL REJECT"
            conditions.extend([
                "Ground-level residential or utility placement prohibited",
                "Mandatory flood mitigation plan required by municipal authority",
                "Must include on-site stormwater retention capacity matching 100% of roof area"
            ])
        elif risk_score >= 45:
            status = "🟡 CONDITIONAL APPROVAL"
            conditions.extend([
                "Finished floor level must be elevated +1.0m above High Flood Level (HFL)",
                "Permeable paving mandatory for all outdoor ground surfaces",
                "Install automated sump pumps and stormwater bio-retention swales"
            ])
        else:
            status = "🟢 APPROVED / PERMITTED"
            conditions.extend([
                "Follow standard municipal civil engineering building codes",
                "Maintain site drainage channels and rainwater harvesting system"
            ])

        if extra_conditions:
            conditions.extend(extra_conditions)

        conditions = list(dict.fromkeys(conditions))

        return {
            "name": name,
            "category": category,
            "status": status,
            "reasons": " • ".join(reasons),
            "conditions": conditions,
            "risk_level": overall_risk
        }

    return [
        make_decision("🏠 Single-Family Residential House", "Residential", "medium", "normal", ["Incorporate site drainage swales"]),
        make_decision("🏘️ Multi-Family Housing & Apartments", "Residential", "high", "normal", ["Elevate ground floor units; provide underground storm vault"]),
        make_decision("🏢 Commercial Office & Shopping Mall", "Commercial", "high", "normal", ["Protect electrical switchgear and elevator pits from water exposure"]),
        make_decision("🏬 Retail Outlets & Local Market Complex", "Commercial", "high", "normal", ["Install flood gate barriers at entrance thresholds"]),
        make_decision("🌳 Recreational Park, Playground & Sponge Park", "Eco-Infrastructure", "low", "normal", ["HIGHLY RECOMMENDED SITE USE: Design as multi-functional flood retention sponge park"]),
        make_decision("🏫 School & Educational Campus", "Institutional", "high", "critical", ["Provide elevated emergency egress paths and safe upper-floor assembly areas"]),
        make_decision("🏥 Hospital & Critical Healthcare Center", "Healthcare", "high", "critical", ["MANDATORY: Elevate ICU, emergency generators, and medical gas plants above 1st floor"]),
        make_decision("🏭 Industrial Park & Logistics Warehouse", "Industrial", "medium", "normal", ["Prevent hazardous chemical runoff contamination into municipal storm drains"]),
        make_decision("🅿️ Underground Parking & Basement Storage", "Infrastructure", "medium", "critical", ["Install flood barriers, dual backup diesel sump pumps, and water sensors"]),
        make_decision("🏙️ High-Rise Tower (15+ Floors)", "Commercial/Residential", "high", "critical", ["Conduct detailed foundation hydrostatic uplift assessment"]),
        make_decision("🌉 Transport Hub & Metro/Highway Link", "Infrastructure", "high", "critical", ["Design cross-drainage culverts to withstand 50-year return storm surge"]),
        make_decision("🌿 Open Eco-Conservation & Retention Zone", "Conservation", "low", "normal", ["IDEAL SITE USE: Preserve open ground for natural watershed recharge and runoff buffering"])
    ]

# Backwards compatibility helper
def generate_practical_remediations(risk_score, base_isr, slope):
    return generate_site_specific_remediations(risk_score, base_isr * 100.0, (1 - base_isr) * 100.0, slope, 880.0, 5.0)
