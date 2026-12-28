import unittest
import numpy as np
from risk_model import MODEL_FEATURES, explain_risk, load_artifacts

class TestShapExplainability(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "rainfall_1h": 35.0,
            "rainfall_6h": 65.0,
            "rainfall_24h": 120.0,
            "rainfall_48h": 150.0,
            "rainfall_72h": 160.0,
            "elevation": 14.0,
            "relative_elevation": -6.5,
            "elevation_percentile": 8.0,
            "slope": 0.8,
            "twi": 12.5,
            "built_up_pct": 75.0,
            "vegetation_pct": 10.0,
            "water_pct": 2.0,
            "drain_distance_m": 450.0,
            "drain_density": 2.5
        }

    def test_explain_risk_returns_required_components(self):
        """Verify explain_risk returns predicted risk, increasing, decreasing, narrative, and caveat."""
        res = explain_risk(self.sample)
        self.assertTrue(res["explainer_available"])
        self.assertIn("predicted_risk", res)
        self.assertIsInstance(res["predicted_risk"], float)
        self.assertIn("increasing_features", res)
        self.assertIn("decreasing_features", res)
        self.assertIn("narrative_explanation", res)
        self.assertIn("causality_caveat", res)

    def test_features_include_actual_values_and_units(self):
        """Verify each factor includes actual values, units, and formatted strings."""
        res = explain_risk(self.sample)
        all_feats = res["increasing_features"] + res["decreasing_features"]
        self.assertEqual(len(all_feats), 15)
        for c in all_feats:
            self.assertIn("feature", c)
            self.assertIn("feature_name", c)
            self.assertIn("actual_value", c)
            self.assertIn("unit", c)
            self.assertIn("formatted_value", c)
            self.assertIn("shap_value", c)
            self.assertIn("impact_direction", c)

    def test_narrative_and_caveat_strictly_non_causal(self):
        """Verify that SHAP explanation describes model reasoning and disclaims causation."""
        res = explain_risk(self.sample)
        narrative = res["narrative_explanation"].lower()
        caveat = res["causality_caveat"].lower()

        # Must mention model baseline or model's reasoning
        self.assertTrue("baseline" in narrative or "reasoning" in narrative or "driven" in narrative)
        # Must clearly state that it is not proof of causation
        self.assertIn("not proof", narrative)
        self.assertIn("not physical hydrodynamic causation", caveat)

    def test_reject_missing_inputs(self):
        """Verify explain_risk rejects missing inputs like predict_risk."""
        bad_sample = self.sample.copy()
        del bad_sample["rainfall_24h"]
        with self.assertRaises(ValueError) as ctx:
            explain_risk(bad_sample)
        self.assertIn("rainfall_24h (missing/None)", str(ctx.exception))

if __name__ == "__main__":
    unittest.main()
