import unittest
import numpy as np
import pandas as pd
import json
import os
from risk_model import MODEL_FEATURES, predict_risk, assess_risk, load_artifacts

class TestCalibrationAndValidation(unittest.TestCase):
    def test_model_features_exact_match(self):
        """Step 2: Confirm that MODEL_FEATURES exactly matches the model's training features."""
        model, explainer, features = load_artifacts()
        self.assertEqual(features, MODEL_FEATURES)
        self.assertEqual(len(features), 15)

    def test_reject_missing_feature_values(self):
        """Step 3: Reject missing feature values."""
        sample = {f: 10.0 for f in MODEL_FEATURES}
        del sample["rainfall_24h"]
        with self.assertRaises(ValueError) as ctx:
            predict_risk(sample)
        self.assertIn("rainfall_24h (missing/None)", str(ctx.exception))

    def test_reject_none_feature_values(self):
        """Step 3: Reject None feature values."""
        sample = {f: 10.0 for f in MODEL_FEATURES}
        sample["elevation"] = None
        with self.assertRaises(ValueError) as ctx:
            predict_risk(sample)
        self.assertIn("elevation (missing/None)", str(ctx.exception))

    def test_reject_nan_or_inf_feature_values(self):
        """Step 3: Reject NaN and Inf feature values."""
        sample_nan = {f: 10.0 for f in MODEL_FEATURES}
        sample_nan["twi"] = np.nan
        with self.assertRaises(ValueError) as ctx:
            predict_risk(sample_nan)
        self.assertIn("twi (NaN/Inf)", str(ctx.exception))

        sample_inf = {f: 10.0 for f in MODEL_FEATURES}
        sample_inf["slope"] = float("inf")
        with self.assertRaises(ValueError) as ctx:
            predict_risk(sample_inf)
        self.assertIn("slope (NaN/Inf)", str(ctx.exception))

    def test_reject_non_numeric_values(self):
        """Step 3: Reject non-numeric feature values."""
        sample = {f: 10.0 for f in MODEL_FEATURES}
        sample["built_up_pct"] = "invalid_string"
        with self.assertRaises(ValueError) as ctx:
            predict_risk(sample)
        self.assertIn("built_up_pct (non-numeric)", str(ctx.exception))

    def test_valid_prediction_returns_float(self):
        """Verify clean input produces a valid probability float."""
        sample = {f: 5.0 for f in MODEL_FEATURES}
        prob = predict_risk(sample)
        self.assertIsInstance(prob, float)
        self.assertTrue(0.0 <= prob <= 100.0)

    def test_assess_risk_metric_naming_and_disclaimer(self):
        """Verify results are labeled Model-Estimated Flood Risk with operational notices."""
        eval_dict = {
            "flood_probability": 45.0,
            "built_up_pct": 50.0,
            "rainfall_24h": 60.0,
            "rainfall_1h": 20.0,
            "slope": 1.5
        }
        res = assess_risk(eval_dict)
        self.assertEqual(res["metric_name"], "Model-Estimated Flood Risk")
        self.assertIn("operational_notice", res)
        self.assertIn("not certified for operational", res["operational_notice"].lower())

    def test_metadata_contains_calibration_and_metrics(self):
        """Verify model_metadata.json contains calibration metrics and operational disclaimer."""
        meta_path = os.path.join("models", "model_metadata.json")
        self.assertTrue(os.path.exists(meta_path))
        with open(meta_path, "r") as f:
            meta = json.load(f)
        self.assertIn("operational_disclaimer", meta)
        self.assertIn("calibration", meta)
        cal = meta["calibration"]["holdout_test_evaluation"]
        self.assertIn("brier_score_calibrated", cal)
        self.assertIn("ece_calibrated", cal)
        self.assertIn("pr_auc", cal)
        self.assertIn("reliability_diagram", cal)

if __name__ == "__main__":
    unittest.main()
