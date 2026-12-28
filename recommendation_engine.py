"""
SpongeX AI Recommendation Engine — Unsupervised Machine Learning Pipeline
Discovers environmental and hydrometeorological archetypes using genuine K-Means clustering
and maps them to expert-reviewed civil and nature-based flood resilience interventions
via a transparent recommendation layer.
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
import joblib

from recommendation_mapping_service import default_mapping_service, RecommendationMappingService

logger = logging.getLogger("recommendation_engine")

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "recommendation_cluster_model.joblib")
SCALER_PATH = os.path.join(MODELS_DIR, "recommendation_scaler.joblib")
PROFILES_PATH = os.path.join(MODELS_DIR, "recommendation_cluster_profiles.json")
METADATA_PATH = os.path.join(MODELS_DIR, "recommendation_metadata.json")

# The 15 verified features ordered identically to training
CLUSTERING_FEATURES = [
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

# Physical bounds for validation
FEATURE_BOUNDS = {
    "rainfall_1h": (0.0, 500.0),
    "rainfall_6h": (0.0, 1000.0),
    "rainfall_24h": (0.0, 1500.0),
    "rainfall_48h": (0.0, 2000.0),
    "rainfall_72h": (0.0, 2500.0),
    "elevation": (-50.0, 5000.0),
    "relative_elevation": (-2000.0, 3000.0),
    "elevation_percentile": (0.0, 100.0),
    "slope": (0.0, 90.0),
    "twi": (0.0, 30.0),
    "built_up_pct": (0.0, 100.0),
    "vegetation_pct": (0.0, 100.0),
    "water_pct": (0.0, 100.0),
    "drain_distance_m": (0.0, 25000.0),
    "drain_density": (0.0, 100.0),
}


class UnsupervisedRecommendationEngine:
    def __init__(
        self,
        model_path: str = MODEL_PATH,
        scaler_path: str = SCALER_PATH,
        profiles_path: str = PROFILES_PATH,
        metadata_path: str = METADATA_PATH,
        mapping_service: Optional[RecommendationMappingService] = None,
    ):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.profiles_path = profiles_path
        self.metadata_path = metadata_path
        self.mapping_service = mapping_service or default_mapping_service

        self.model = None
        self.scaler = None
        self.profiles = {}
        self.metadata = {}
        self.is_loaded = False
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load trained clustering model, fitted scaler, statistical profiles, and metadata."""
        if not (os.path.exists(self.model_path) and os.path.exists(self.scaler_path)):
            logger.warning(
                f"Clustering model or scaler not found at {self.model_path} / {self.scaler_path}."
            )
            self.is_loaded = False
            return

        try:
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)

            if os.path.exists(self.profiles_path):
                with open(self.profiles_path, "r", encoding="utf-8") as f:
                    self.profiles = json.load(f)

            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)

            self.is_loaded = True
            logger.info("Unsupervised recommendation clustering artifacts successfully loaded.")
        except Exception as e:
            logger.error(f"Error loading clustering model artifacts: {e}")
            self.is_loaded = False

    def validate_features(self, feat_dict: Dict[str, float]) -> Tuple[bool, List[str]]:
        """Validate feature types, presence, and physically plausible ranges."""
        errors = []
        for feat in CLUSTERING_FEATURES:
            if feat not in feat_dict or feat_dict[feat] is None:
                errors.append(f"Missing required feature: '{feat}'")
                continue
            try:
                val = float(feat_dict[feat])
                if np.isnan(val) or np.isinf(val):
                    errors.append(f"Feature '{feat}' is NaN or Inf")
                    continue
                min_b, max_b = FEATURE_BOUNDS.get(feat, (-np.inf, np.inf))
                if not (min_b <= val <= max_b):
                    errors.append(
                        f"Feature '{feat}' value {val} is outside plausible physical range [{min_b}, {max_b}]"
                    )
            except (ValueError, TypeError):
                errors.append(f"Feature '{feat}' cannot be parsed as numeric float")
        return len(errors) == 0, errors

    def predict_cluster(
        self, features_dict: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Standardize query features, predict cluster assignment, calculate Euclidean distance
        to centroid, and detect potential out-of-distribution conditions.
        """
        if not self.is_loaded or self.model is None or self.scaler is None:
            raise RuntimeError(
                "Recommendation cluster model is not loaded. Run train_recommendation_cluster_model.py first."
            )

        fatal_errors = []
        boundary_warnings = []
        for feat in CLUSTERING_FEATURES:
            if feat not in features_dict or features_dict[feat] is None:
                fatal_errors.append(f"Missing required feature: '{feat}'")
                continue
            try:
                val = float(features_dict[feat])
                if np.isnan(val) or np.isinf(val):
                    fatal_errors.append(f"Feature '{feat}' is NaN or Inf")
                    continue
                min_b, max_b = FEATURE_BOUNDS.get(feat, (-np.inf, np.inf))
                if not (min_b <= val <= max_b):
                    boundary_warnings.append(
                        f"Feature '{feat}' value {val} is outside expected range [{min_b}, {max_b}]"
                    )
            except (ValueError, TypeError):
                fatal_errors.append(f"Feature '{feat}' cannot be parsed as numeric float")

        if fatal_errors:
            raise ValueError(f"Feature validation failed: {'; '.join(fatal_errors)}")

        has_boundary_warning = len(boundary_warnings) > 0

        # Construct clamped 1D vector ordered by CLUSTERING_FEATURES for numerical safety
        clamped_row = []
        for f in CLUSTERING_FEATURES:
            val = float(features_dict[f])
            min_b, max_b = FEATURE_BOUNDS.get(f, (-np.inf, np.inf))
            clamped_row.append(max(min_b, min(max_b, val)))

        feature_vector = np.array([clamped_row], dtype=np.float64)

        # Preprocessing: identical StandardScaler transform
        scaled_vector = self.scaler.transform(feature_vector)

        # Unsupervised assignment
        cluster_id = int(self.model.predict(scaled_vector)[0])
        centroid = self.model.cluster_centers_[cluster_id]

        # Calculate exact Euclidean distance in scaled feature space
        dist_to_centroid = float(np.linalg.norm(scaled_vector[0] - centroid))

        # Check against cluster distance distribution for outlier / novel condition detection
        cluster_prof = self.profiles.get(str(cluster_id), {})
        dist_distr = cluster_prof.get("distance_distribution", {})
        p95_dist = dist_distr.get("p95_distance_to_centroid", 3.0)
        p99_dist = dist_distr.get("p99_distance_to_centroid", 4.5)

        is_outlier = (dist_to_centroid > p99_dist) or has_boundary_warning
        uncertainty_level = "Low"
        if dist_to_centroid > p99_dist or has_boundary_warning:
            uncertainty_level = "High (Out-of-Distribution Query)"
        elif dist_to_centroid > p95_dist:
            uncertainty_level = "Moderate (Boundary Point)"

        return {
            "cluster_id": cluster_id,
            "distance_to_centroid": round(dist_to_centroid, 3),
            "is_outlier": is_outlier,
            "uncertainty_level": uncertainty_level,
            "p95_distance_threshold": p95_dist,
            "p99_distance_threshold": p99_dist,
            "cluster_profile": cluster_prof,
        }

    def generate_recommendations(
        self,
        features_dict: Dict[str, float],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        End-to-end unsupervised recommendation pipeline:
        Feature validation -> Scaler transform -> Cluster assignment ->
        Distance/Uncertainty scoring -> Transparent Expert Mapping -> Structured Output.
        """
        context = context or {}
        location_name = context.get("location_name", "Selected Site")
        observation_time = context.get("observation_time", "Real-Time Scenario")

        try:
            cluster_result = self.predict_cluster(features_dict)
            cluster_id = cluster_result["cluster_id"]
            cluster_prof = cluster_result["cluster_profile"]
            is_outlier = cluster_result["is_outlier"]
            uncertainty_level = cluster_result["uncertainty_level"]
            distance = cluster_result["distance_to_centroid"]

            # Map to approved expert actions via transparent mapping layer
            mapping_result = self.mapping_service.get_recommendations_for_cluster(
                cluster_id=cluster_id,
                is_outlier=is_outlier,
                cluster_profile=cluster_prof,
                query_features=features_dict,
            )

            # Combine into final structured bundle
            return {
                "status": "success",
                "location_name": location_name,
                "observation_time": observation_time,
                "cluster_id": cluster_id,
                "archetype_title": cluster_prof.get("title", f"Archetype {cluster_id}"),
                "archetype_description": cluster_prof.get("description", ""),
                "primary_focus": cluster_prof.get("primary_focus", ""),
                "distance_to_centroid": distance,
                "uncertainty_level": uncertainty_level,
                "is_outlier": is_outlier,
                "cluster_profile": cluster_prof,
                "mapped_actions": mapping_result["actions"],
                "approval_status": mapping_result["approval_status"],
                "reviewer": mapping_result["reviewer"],
                "review_date": mapping_result["review_date"],
                "evidence_reference": mapping_result["evidence_reference"],
                "hydrological_rationale": mapping_result["hydrological_rationale"],
                "uncertainty_caveat": mapping_result["uncertainty_caveat"],
                "further_assessment_required": mapping_result["further_assessment_required"],
                "assessment_notice": mapping_result["assessment_notice"],
                "model_version": self.metadata.get("model_version", "2.0.0-unsupervised-ai"),
                "model_type": self.metadata.get("model_type", "KMeans_Clustering"),
                "selected_k": self.metadata.get("selected_k", 5),
                "evaluation_metrics": self.metadata.get("selected_model_metrics", {}),
                "operational_metrics": self.mapping_service.get_operational_metrics(),
            }

        except Exception as e:
            logger.error(f"Failed to generate unsupervised recommendations: {e}")
            return {
                "status": "error",
                "error_message": str(e),
                "location_name": location_name,
                "observation_time": observation_time,
                "cluster_id": None,
                "archetype_title": "Undetermined",
                "mapped_actions": [],
                "approval_status": "Execution Failed",
                "further_assessment_required": True,
                "assessment_notice": f"Model execution error: {e}. Standard engineering survey required.",
            }


# Singleton engine instance
default_engine = UnsupervisedRecommendationEngine()


def generate_ai_recommendations(structured_input: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Backwards-compatible API entry point for SpongeX dashboard.
    Accepts structured input from app.py, invokes the genuine Unsupervised Clustering
    pipeline, and returns a list of action dictionaries formatted for display.
    """
    # 1. Extract features from structured_input
    # Priority: explicit 'features' dict, else compose from physical_metrics and top-level fields
    raw_feats = structured_input.get("features", {})
    metrics = structured_input.get("physical_metrics", {})
    prob = float(structured_input.get("flood_probability", 0.0))

    feat_dict = {}
    for feat in CLUSTERING_FEATURES:
        if feat in raw_feats:
            feat_dict[feat] = float(raw_feats[feat])
        elif feat in metrics:
            feat_dict[feat] = float(metrics[feat])
        elif feat in structured_input:
            feat_dict[feat] = float(structured_input[feat])
        else:
            # Sane physical fallback if caller passed only partial metrics
            if feat == "rainfall_24h":
                feat_dict[feat] = float(structured_input.get("rainfall_24h", 120.0))
            elif feat == "rainfall_1h":
                feat_dict[feat] = float(structured_input.get("rainfall_1h", feat_dict.get("rainfall_24h", 120.0) * 0.28))
            elif feat == "rainfall_6h":
                feat_dict[feat] = float(structured_input.get("rainfall_6h", feat_dict.get("rainfall_24h", 120.0) * 0.62))
            elif feat == "rainfall_48h":
                feat_dict[feat] = float(structured_input.get("rainfall_48h", feat_dict.get("rainfall_24h", 120.0) * 1.35))
            elif feat == "rainfall_72h":
                feat_dict[feat] = float(structured_input.get("rainfall_72h", feat_dict.get("rainfall_24h", 120.0) * 1.58))
            elif feat == "relative_elevation":
                feat_dict[feat] = float(metrics.get("relative_elevation", 0.0))
            elif feat == "elevation_percentile":
                feat_dict[feat] = float(metrics.get("elevation_percentile", 50.0))
            elif feat == "water_pct":
                feat_dict[feat] = float(metrics.get("water_pct", 0.5))
            elif feat == "drain_density":
                feat_dict[feat] = float(metrics.get("drain_density", 2.0))
            elif feat in metrics:
                feat_dict[feat] = float(metrics[feat])
            else:
                feat_dict[feat] = 0.0

    context = {
        "location_name": structured_input.get("location_name", "Selected Site"),
        "observation_time": structured_input.get("observation_time", "Real-Time Scenario"),
        "flood_probability": prob,
    }

    # 2. Run unsupervised clustering recommendation engine
    res = default_engine.generate_recommendations(feat_dict, context)

    # 3. Format output list
    output_recommendations = []

    if res.get("status") == "error" or res.get("further_assessment_required"):
        notice = res.get("assessment_notice", "Further assessment required.")
        output_recommendations.append({
            "category": "Hydrological Advisory",
            "title": "Further Assessment Required",
            "description": notice,
            "impact": "Pre-mitigation engineering investigation",
            "priority": "High",
            "cluster_id": res.get("cluster_id"),
            "archetype_title": res.get("archetype_title", "Unclassified"),
            "approval_status": res.get("approval_status", "Pending Review"),
            "evidence": res.get("evidence_reference", "None"),
            "uncertainty": res.get("uncertainty_level", "High"),
            "full_result": res,
        })

    # Add approved actions
    for act in res.get("mapped_actions", []):
        output_recommendations.append({
            "category": act.get("category", "Stormwater Mitigation"),
            "title": act.get("title", "Mitigation Action"),
            "description": act.get("description", ""),
            "impact": act.get("typical_impact", "Runoff Attenuation"),
            "priority": act.get("priority", "Medium"),
            "action_id": act.get("action_id", ""),
            "cluster_id": res.get("cluster_id"),
            "archetype_title": res.get("archetype_title", ""),
            "approval_status": res.get("approval_status", "Approved"),
            "evidence": act.get("standard_reference", res.get("evidence_reference", "")),
            "reason": act.get("reason", ""),
            "uncertainty": res.get("uncertainty_level", "Low"),
            "full_result": res,
        })

    return output_recommendations


def get_cluster_distribution_data() -> pd.DataFrame:
    """Return DataFrame of cluster sizes, percentages, and archetype titles for plotting."""
    profiles = default_engine.profiles
    records = []
    for c_id, prof in profiles.items():
        records.append({
            "Cluster ID": int(c_id),
            "Archetype": prof.get("title", f"Cluster {c_id}"),
            "Record Count": prof.get("record_count", 0),
            "Share (%)": prof.get("record_percentage", 0.0),
            "Representative Event": prof.get("representative_record", {}).get("event_id", "N/A"),
            "City": prof.get("representative_record", {}).get("city", "N/A"),
        })
    df = pd.DataFrame(records).sort_values("Cluster ID")
    return df


def get_cluster_profiles_summary_df() -> pd.DataFrame:
    """Return DataFrame comparing key feature medians across all clusters."""
    profiles = default_engine.profiles
    rows = []
    for c_id, prof in profiles.items():
        stats = prof.get("feature_statistics", {})
        rows.append({
            "Cluster": f"Cluster {c_id}",
            "Archetype Name": prof.get("title", ""),
            "Records": prof.get("record_count", 0),
            "Median Elev (m)": stats.get("elevation", {}).get("median", 0.0),
            "Rel Elev (m)": stats.get("relative_elevation", {}).get("median", 0.0),
            "Slope (°)": stats.get("slope", {}).get("median", 0.0),
            "TWI": stats.get("twi", {}).get("median", 0.0),
            "Built-up (%)": stats.get("built_up_pct", {}).get("median", 0.0),
            "Veg (%)": stats.get("vegetation_pct", {}).get("median", 0.0),
            "24h Rain (mm)": stats.get("rainfall_24h", {}).get("median", 0.0),
            "Drain Dist (m)": stats.get("drain_distance_m", {}).get("median", 0.0),
        })
    return pd.DataFrame(rows).sort_values("Cluster")


def get_feature_comparison_data(
    site_features: Dict[str, float], cluster_id: int
) -> pd.DataFrame:
    """
    Return DataFrame comparing current site features against assigned cluster median
    and overall dataset medians for key physical and hydrological indicators.
    """
    cluster_prof = default_engine.profiles.get(str(cluster_id), {})
    c_stats = cluster_prof.get("feature_statistics", {})

    key_indicators = [
        ("Rainfall 24h (mm)", "rainfall_24h", 1.0),
        ("Elevation (m)", "elevation", 1.0),
        ("Relative Elevation (m)", "relative_elevation", 1.0),
        ("Slope (°)", "slope", 1.0),
        ("Topographic Wetness (TWI)", "twi", 1.0),
        ("Built-up Area (%)", "built_up_pct", 1.0),
        ("Vegetation Cover (%)", "vegetation_pct", 1.0),
        ("Drain Distance (m)", "drain_distance_m", 1.0),
    ]

    rows = []
    for label, feat_key, _ in key_indicators:
        site_val = float(site_features.get(feat_key, 0.0))
        cluster_median = float(c_stats.get(feat_key, {}).get("median", site_val))
        rows.append({
            "Indicator": label,
            "Current Site": round(site_val, 2),
            "Cluster Median": round(cluster_median, 2),
        })
    return pd.DataFrame(rows)

