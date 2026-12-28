"""
Unit test suite for the Unsupervised Machine Learning Recommendation Pipeline in SpongeX.

Tests:
1. Model artifact integrity and metadata metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz)
2. Strict physical feature validation and bounds checking
3. Deterministic clustering inference and outlier / novel condition detection
4. Transparent recommendation mapping with engineering standards (no fabricated labels)
5. Robust handling of missing data, invalid values, unseen conditions, and model failures
6. Operational metrics tracking (coverage, review status, further assessment required)
"""

import os
import unittest
import numpy as np
import pandas as pd
import joblib

from recommendation_engine import (
    CLUSTERING_FEATURES,
    FEATURE_BOUNDS,
    UnsupervisedRecommendationEngine,
    default_engine,
    generate_ai_recommendations,
    get_cluster_distribution_data,
    get_cluster_profiles_summary_df,
    get_feature_comparison_data,
)
from recommendation_mapping_service import (
    RecommendationMappingService,
    default_mapping_service,
)


class TestUnsupervisedModelArtifacts(unittest.TestCase):
    def test_artifacts_exist(self):
        """Verify model, scaler, profiles, and metadata files exist."""
        self.assertTrue(os.path.exists("models/recommendation_cluster_model.joblib"))
        self.assertTrue(os.path.exists("models/recommendation_scaler.joblib"))
        self.assertTrue(os.path.exists("models/recommendation_cluster_profiles.json"))
        self.assertTrue(os.path.exists("models/recommendation_metadata.json"))
        self.assertTrue(os.path.exists("data/recommendation_catalogue.json"))

    def test_metadata_unsupervised_metrics_presence(self):
        """Verify metadata contains genuine unsupervised metrics and no supervised metrics."""
        meta = default_engine.metadata
        self.assertEqual(meta.get("model_type"), "KMeans_Clustering")
        self.assertEqual(meta.get("selected_k"), 5)
        self.assertEqual(meta.get("total_records_trained"), 6438)

        metrics = meta.get("selected_model_metrics", {})
        self.assertIn("silhouette_score", metrics)
        self.assertIn("davies_bouldin_index", metrics)
        self.assertIn("calinski_harabasz_index", metrics)
        self.assertIn("stability_mean_ari", metrics)

        # Silhouette score must be reasonable for spatial clustering
        self.assertTrue(0.20 <= metrics["silhouette_score"] <= 1.0)
        self.assertTrue(metrics["davies_bouldin_index"] > 0.0)
        self.assertTrue(metrics["calinski_harabasz_index"] > 500.0)
        self.assertTrue(metrics["stability_mean_ari"] >= 0.90)

        # Confirm NO supervised accuracy/F1 fabricated in unsupervised metadata
        self.assertNotIn("accuracy", metrics)
        self.assertNotIn("f1_score", metrics)
        self.assertNotIn("precision", metrics)
        self.assertNotIn("recall", metrics)

    def test_dbscan_comparison_documented(self):
        """Verify DBSCAN evaluation is empirically documented in metadata."""
        meta = default_engine.metadata
        self.assertIn("dbscan_comparison", meta)
        db_comp = meta["dbscan_comparison"]
        self.assertEqual(db_comp.get("selection_verdict"), "REJECTED_FOR_PRODUCTION")
        self.assertIn("scientific_justification", db_comp)
        self.assertTrue(len(db_comp.get("evaluations", [])) >= 3)


class TestFeatureValidationAndBounds(unittest.TestCase):
    def setUp(self):
        self.engine = default_engine
        self.valid_features = {
            "rainfall_1h": 25.0,
            "rainfall_6h": 60.0,
            "rainfall_24h": 110.0,
            "rainfall_48h": 150.0,
            "rainfall_72h": 180.0,
            "elevation": 890.0,
            "relative_elevation": -8.0,
            "elevation_percentile": 25.0,
            "slope": 1.8,
            "twi": 10.5,
            "built_up_pct": 82.0,
            "vegetation_pct": 15.0,
            "water_pct": 0.5,
            "drain_distance_m": 280.0,
            "drain_density": 2.2,
        }

    def test_valid_features_pass(self):
        """Verify valid physical input dictionary passes validation."""
        is_valid, errors = self.engine.validate_features(self.valid_features)
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)

    def test_missing_feature_rejected(self):
        """Verify missing feature fails validation with specific error."""
        bad = self.valid_features.copy()
        del bad["twi"]
        is_valid, errors = self.engine.validate_features(bad)
        self.assertFalse(is_valid)
        self.assertTrue(any("Missing required feature: 'twi'" in e for e in errors))

    def test_negative_rainfall_rejected(self):
        """Verify negative rainfall fails physical bounds."""
        bad = self.valid_features.copy()
        bad["rainfall_24h"] = -15.0
        is_valid, errors = self.engine.validate_features(bad)
        self.assertFalse(is_valid)
        self.assertTrue(any("rainfall_24h" in e for e in errors))

    def test_built_up_exceeding_100_rejected(self):
        """Verify built_up_pct > 100% fails physical bounds."""
        bad = self.valid_features.copy()
        bad["built_up_pct"] = 105.0
        is_valid, errors = self.engine.validate_features(bad)
        self.assertFalse(is_valid)
        self.assertTrue(any("built_up_pct" in e for e in errors))

    def test_nan_or_inf_rejected(self):
        """Verify NaN or Inf values are rejected."""
        bad = self.valid_features.copy()
        bad["elevation"] = float("nan")
        is_valid, errors = self.engine.validate_features(bad)
        self.assertFalse(is_valid)
        self.assertTrue(any("elevation" in e for e in errors))


class TestClusteringInferenceAndOutliers(unittest.TestCase):
    def setUp(self):
        self.engine = default_engine
        self.valid_features = {
            "rainfall_1h": 20.0,
            "rainfall_6h": 50.0,
            "rainfall_24h": 100.0,
            "rainfall_48h": 130.0,
            "rainfall_72h": 160.0,
            "elevation": 910.0,
            "relative_elevation": 12.0,
            "elevation_percentile": 72.0,
            "slope": 1.8,
            "twi": 10.77,
            "built_up_pct": 85.0,
            "vegetation_pct": 14.0,
            "water_pct": 0.5,
            "drain_distance_m": 310.0,
            "drain_density": 1.6,
        }

    def test_clustering_predict_determinism(self):
        """Verify identical inputs yield identical cluster and distance."""
        res1 = self.engine.predict_cluster(self.valid_features)
        res2 = self.engine.predict_cluster(self.valid_features)
        self.assertEqual(res1["cluster_id"], res2["cluster_id"])
        self.assertAlmostEqual(res1["distance_to_centroid"], res2["distance_to_centroid"], places=4)
        self.assertIn(res1["cluster_id"], range(5))
        self.assertTrue(res1["distance_to_centroid"] >= 0.0)

    def test_outlier_detection(self):
        """Verify extreme synthetic query triggers outlier flag and high uncertainty."""
        extreme_features = self.valid_features.copy()
        # Extreme values far outside normal training distribution
        extreme_features["drain_distance_m"] = 18000.0
        extreme_features["rainfall_24h"] = 1200.0
        extreme_features["relative_elevation"] = 400.0

        res = self.engine.predict_cluster(extreme_features)
        self.assertTrue(res["is_outlier"])
        self.assertEqual(res["uncertainty_level"], "High (Out-of-Distribution Query)")
        self.assertTrue(res["distance_to_centroid"] > res["p99_distance_threshold"])


class TestTransparentRecommendationMapping(unittest.TestCase):
    def setUp(self):
        self.mapping_svc = default_mapping_service

    def test_all_five_clusters_mapped_to_approved_actions(self):
        """Verify each discovered cluster archetype has approved mitigation actions."""
        for c in range(5):
            res = self.mapping_svc.get_recommendations_for_cluster(c)
            self.assertTrue(res["is_approved"], f"Cluster {c} mapping is not approved")
            self.assertEqual(res["approval_status"], "Approved")
            self.assertFalse(res["further_assessment_required"])
            self.assertTrue(len(res["actions"]) >= 2, f"Cluster {c} has fewer than 2 actions")
            for act in res["actions"]:
                self.assertIn("standard_reference", act)
                self.assertTrue(len(act["standard_reference"]) > 5)

    def test_unmapped_cluster_returns_further_assessment(self):
        """Verify unmapped cluster (e.g. cluster 99) safely returns 'Further assessment required'."""
        res = self.mapping_svc.get_recommendations_for_cluster(99)
        self.assertFalse(res["is_approved"])
        self.assertTrue(res["further_assessment_required"])
        self.assertIn("Further hydrological assessment required", res["assessment_notice"])
        self.assertEqual(len(res["actions"]), 0)

    def test_outlier_mapping_triggers_further_assessment(self):
        """Verify outlier condition triggers further assessment advisory notice."""
        res = self.mapping_svc.get_recommendations_for_cluster(cluster_id=0, is_outlier=True)
        self.assertTrue(res["further_assessment_required"])
        self.assertIn("Novel / Out-of-Distribution Condition Detected", res["assessment_notice"])

    def test_operational_metrics(self):
        """Verify operational audit metrics calculation."""
        metrics = self.mapping_svc.get_operational_metrics()
        self.assertEqual(metrics["total_clusters_mapped"], 5)
        self.assertEqual(metrics["approved_clusters_count"], 5)
        self.assertEqual(metrics["recommendation_coverage_pct"], 100.0)
        self.assertTrue(metrics["total_candidate_actions"] >= 7)
        self.assertTrue(metrics["governing_standards_count"] >= 3)


class TestEndToEndRecommendationEngine(unittest.TestCase):
    def test_generate_ai_recommendations_full_flow(self):
        """Verify full pipeline execution through generate_ai_recommendations."""
        input_data = {
            "features": {
                "rainfall_1h": 30.0,
                "rainfall_6h": 65.0,
                "rainfall_24h": 120.0,
                "rainfall_48h": 160.0,
                "rainfall_72h": 190.0,
                "elevation": 885.0,
                "relative_elevation": -12.0,
                "elevation_percentile": 20.0,
                "slope": 1.8,
                "twi": 10.77,
                "built_up_pct": 88.0,
                "vegetation_pct": 11.0,
                "water_pct": 0.5,
                "drain_distance_m": 220.0,
                "drain_density": 2.4,
            },
            "location_name": "Koramangala, Bengaluru",
            "observation_time": "2026-11-19 23:00",
            "flood_probability": 72.5,
        }

        recs = generate_ai_recommendations(input_data)
        self.assertTrue(len(recs) >= 2)
        # Cluster 2 is the Urban Depression Basin archetype
        top_rec = recs[0]
        self.assertIn("title", top_rec)
        self.assertIn("category", top_rec)
        self.assertIn("priority", top_rec)
        self.assertIn("impact", top_rec)
        self.assertIn("evidence", top_rec)
        self.assertEqual(top_rec["approval_status"], "Approved")

        # Check full_result attached
        full_res = top_rec["full_result"]
        self.assertEqual(full_res["cluster_id"], 2)
        self.assertEqual(full_res["archetype_title"], "Urban Depression Basin with High Moisture Accumulation")
        self.assertEqual(full_res["uncertainty_level"], "Low")

    def test_backwards_compatibility_with_minimal_physical_metrics(self):
        """Verify legacy caller with only physical_metrics works without error."""
        legacy_input = {
            "flood_probability": 45.0,
            "physical_metrics": {
                "elevation": 10.0,
                "slope": 1.5,
                "twi": 9.0,
                "built_up_pct": 72.0,
                "vegetation_pct": 27.0,
                "drain_distance_m": 450.0,
            },
            "location_name": "Egmore, Chennai",
        }
        recs = generate_ai_recommendations(legacy_input)
        self.assertTrue(len(recs) >= 1)
        self.assertIn("cluster_id", recs[0])

    def test_dataframe_helper_functions(self):
        """Verify UI visualization helper functions return valid DataFrames."""
        df_dist = get_cluster_distribution_data()
        self.assertEqual(len(df_dist), 5)
        self.assertIn("Cluster ID", df_dist.columns)
        self.assertIn("Share (%)", df_dist.columns)

        df_prof = get_cluster_profiles_summary_df()
        self.assertEqual(len(df_prof), 5)
        self.assertIn("Median Elev (m)", df_prof.columns)
        self.assertIn("Rel Elev (m)", df_prof.columns)

        sample_feats = {
            "rainfall_24h": 100.0,
            "elevation": 900.0,
            "relative_elevation": 5.0,
            "slope": 1.8,
            "twi": 10.5,
            "built_up_pct": 80.0,
            "vegetation_pct": 18.0,
            "drain_distance_m": 300.0,
        }
        df_comp = get_feature_comparison_data(sample_feats, cluster_id=0)
        self.assertTrue(len(df_comp) >= 7)
        self.assertIn("Indicator", df_comp.columns)
        self.assertIn("Current Site", df_comp.columns)
        self.assertIn("Cluster Median", df_comp.columns)


if __name__ == "__main__":
    unittest.main()
