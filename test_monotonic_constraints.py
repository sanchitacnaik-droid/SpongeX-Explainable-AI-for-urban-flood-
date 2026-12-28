import unittest
import numpy as np
from risk_model import MODEL_FEATURES

class TestMonotonicConstraints(unittest.TestCase):
    def setUp(self):
        # Defensible physical constraints dictionary
        self.feature_constraints = {
            "rainfall_1h": (1, "Short-term cloudburst intensity drives infiltration excess."),
            "rainfall_6h": (1, "Medium-term storm accumulation saturates urban micro-catchments."),
            "rainfall_24h": (1, "Daily storm volume exceeds stormwater drainage capacity."),
            "rainfall_48h": (1, "Multi-day accumulation raises antecedent soil moisture."),
            "rainfall_72h": (1, "Prolonged rainfall drives sustained riverine and backwater inundation."),
            "elevation": (0, "UNCONSTRAINED: Regional elevations vary widely (plateau vs coastal). Universal negative constraint would bias multi-city transfer."),
            "relative_elevation": (-1, "Depression storage: low points relative to local city baseline accumulate surface runoff."),
            "elevation_percentile": (-1, "Normalized intra-city topographic percentile: lowest percentiles correspond to low-lying retention basins."),
            "slope": (0, "UNCONSTRAINED: Flat ground causes ponding, but steep valleys channel flash runoff and deposit run-on at slope bases."),
            "twi": (1, "Topographic Wetness Index ln(a/tan beta): higher specific catchment and flatter slope dictate higher accumulation tendency."),
            "built_up_pct": (1, "Urban impervious surfaces prevent infiltration and increase runoff coefficient."),
            "vegetation_pct": (-1, "Vegetated cover provides canopy interception and soil root percolation, attenuating runoff."),
            "water_pct": (0, "UNCONSTRAINED: Existing water bodies and wetlands exhibit non-monotonic boundary and storage dynamics."),
            "drain_distance_m": (0, "UNCONSTRAINED: Overloaded drains overflow during heavy storms, causing severe flooding in close proximity."),
            "drain_density": (0, "UNCONSTRAINED: Drains are preferentially built in flood-prone areas (endogeneity bias); density is not conveyance.")
        }
        self.constraints_tuple = tuple(self.feature_constraints[f][0] for f in MODEL_FEATURES)

    def test_tuple_length_is_exactly_15(self):
        """Verify that the constraint tuple has exactly 15 entries."""
        self.assertEqual(len(self.constraints_tuple), 15, "Constraint tuple must have exactly 15 elements.")
        self.assertEqual(len(MODEL_FEATURES), 15, "MODEL_FEATURES must have exactly 15 elements.")

    def test_order_matches_model_features(self):
        """Verify that the order matches MODEL_FEATURES exactly."""
        for idx, feat in enumerate(MODEL_FEATURES):
            self.assertIn(feat, self.feature_constraints, f"Feature {feat} must be in feature_constraints mapping.")
            direction, rationale = self.feature_constraints[feat]
            self.assertEqual(self.constraints_tuple[idx], direction)
            self.assertIsInstance(rationale, str)
            self.assertTrue(len(rationale) > 10, f"Rationale for {feat} must be documented.")

    def test_absolute_elevation_and_drain_unconstrained(self):
        """Verify that absolute elevation and drainage features are scientifically unconstrained (0)."""
        # Absolute elevation must not have a global negative constraint across multi-city data
        self.assertEqual(self.feature_constraints["elevation"][0], 0, "Absolute elevation must be unconstrained across multi-city datasets.")
        # Slope must not be forced negative due to steep valley runoff concentration
        self.assertEqual(self.feature_constraints["slope"][0], 0, "Slope must be unconstrained.")
        # Drain distance must not be forced positive due to drain overflow risk near channels
        self.assertEqual(self.feature_constraints["drain_distance_m"][0], 0, "Drain distance must be unconstrained.")
        # Drain density must not be forced negative due to municipal installation bias
        self.assertEqual(self.feature_constraints["drain_density"][0], 0, "Drain density must be unconstrained.")

    def test_rainfall_strictly_positive(self):
        """Verify that all rainfall features monotonically increase flood risk (+1)."""
        for r_feat in ["rainfall_1h", "rainfall_6h", "rainfall_24h", "rainfall_48h", "rainfall_72h"]:
            self.assertEqual(self.feature_constraints[r_feat][0], 1, f"{r_feat} must have positive monotonic constraint (+1).")

    def test_impervious_and_vegetation_defensible(self):
        """Verify built-up is positive and vegetation is negative."""
        self.assertEqual(self.feature_constraints["built_up_pct"][0], 1)
        self.assertEqual(self.feature_constraints["vegetation_pct"][0], -1)

if __name__ == "__main__":
    unittest.main()
