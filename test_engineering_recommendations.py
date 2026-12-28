import unittest
import numpy as np
from risk_model import assess_risk

class TestEngineeringRecommendations(unittest.TestCase):
    def setUp(self):
        self.sample_eval = {
            "flood_probability": 55.0,
            "built_up_pct": 60.0,
            "rainfall_24h": 80.0,
            "rainfall_1h": 25.0,
            "slope": 1.2
        }

    def test_composite_runoff_coefficient(self):
        """Verify composite runoff coefficient C formula and bounds."""
        res = assess_risk(self.sample_eval)
        # C = 0.20 + 0.70 * (60.0 / 100.0) = 0.62
        expected_c = round(0.20 + 0.70 * 0.60, 3)
        self.assertEqual(res["composite_runoff_coefficient_C"], expected_c)
        self.assertTrue(0.20 <= res["composite_runoff_coefficient_C"] <= 0.90)

    def test_detention_volume_calculation_and_units(self):
        """Verify detention volume V = 10 * C * P_24 * 0.25 (m^3/ha)."""
        res = assess_risk(self.sample_eval)
        c = res["composite_runoff_coefficient_C"]
        expected_v = round(c * (80.0 / 1000.0) * 10000.0 * 0.25, 2)
        self.assertEqual(res["detention_volume_m3_ha"], expected_v)
        self.assertEqual(res["preliminary_planning_estimates"]["detention_storage_m3_per_ha"], expected_v)
        self.assertIn("detention_assumptions", res["preliminary_planning_estimates"])
        self.assertIn("Modified Rational Method", res["preliminary_planning_estimates"]["detention_assumptions"])

    def test_bioswale_hydraulic_sizing(self):
        """Verify bioswale dimensions follow Manning's open-channel hydraulics."""
        res = assess_risk(self.sample_eval)
        pe = res["preliminary_planning_estimates"]
        self.assertIn("bioswale_bottom_width_m", pe)
        self.assertIn("bioswale_top_width_m", pe)
        self.assertEqual(pe["bioswale_design_depth_m"], 0.15)
        self.assertEqual(pe["bioswale_side_slope"], "3:1 (H:V)")
        self.assertEqual(pe["bioswale_manning_n"], 0.035)
        self.assertTrue(pe["bioswale_bottom_width_m"] >= 0.50)
        self.assertTrue(pe["bioswale_top_width_m"] >= pe["bioswale_bottom_width_m"] + 2 * 3.0 * 0.15)
        self.assertIn("bioswale_design_velocity_m_s", pe)

    def test_no_false_measured_drain_deficit_claim(self):
        """Verify drainage expansion is labeled as an on-site attenuation target, not a measured pipe deficit."""
        res = assess_risk(self.sample_eval)
        pe = res["preliminary_planning_estimates"]
        self.assertIn("on_site_runoff_attenuation_target_pct", pe)
        self.assertIn("engineering_caveat", res)
        self.assertIn("PRELIMINARY PLANNING ESTIMATES", res["engineering_caveat"])
        self.assertIn("actual facility sizing requires detailed", res["engineering_caveat"].lower())

    def test_permeable_pavement_target_is_planning_benchmark(self):
        """Verify permeable paving is documented as a planning intervention benchmark."""
        res = assess_risk(self.sample_eval)
        pe = res["preliminary_planning_estimates"]
        self.assertIn("permeable_paving_retrofit_target_pct", pe)
        self.assertTrue(0.0 <= pe["permeable_paving_retrofit_target_pct"] <= 60.0)

    def test_statutory_caveat_present(self):
        """Verify statutory caveat makes clear this is not a building permit approval."""
        res = assess_risk(self.sample_eval)
        self.assertIn("statutory_caveat", res)
        self.assertIn("not constitute an authoritative statutory building approval", res["statutory_caveat"].lower())

    def test_planning_tiers(self):
        """Verify all three planning screening tiers return appropriate advice."""
        # Low tier (< 35%)
        low = assess_risk({**self.sample_eval, "flood_probability": 20.0})
        self.assertEqual(low["planning_tier"], "Low Vulnerability Screening Tier")
        self.assertEqual(low["risk_level"], "LOW VULNERABILITY")

        # Moderate tier (35 - 65%)
        mod = assess_risk({**self.sample_eval, "flood_probability": 45.0})
        self.assertEqual(mod["planning_tier"], "Moderate Vulnerability Screening Tier")
        self.assertEqual(mod["risk_level"], "MODERATE VULNERABILITY")

        # High tier (>= 65%)
        high = assess_risk({**self.sample_eval, "flood_probability": 80.0})
        self.assertEqual(high["planning_tier"], "Elevated Hazard Screening Tier")
        self.assertEqual(high["risk_level"], "CRITICAL HIGH")

if __name__ == "__main__":
    unittest.main()
