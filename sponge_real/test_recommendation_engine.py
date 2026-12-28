import unittest

from recommendation_engine import generate_recommendations


def make_input(**overrides):
    values = {
        "location": "Example ward, Bengaluru",
        "assessed_at": "2026-10-26T17:00:00+00:00",
        "flood_probability": 20.0,
        "risk_classification": "LOW VULNERABILITY",
        "rainfall_scenario": {
            "active_window": "24-Hour Event Accumulation (mm)",
            "rainfall_1h_mm": 5.6,
            "rainfall_6h_mm": 12.4,
            "rainfall_24h_mm": 20.0,
            "rainfall_48h_mm": 27.0,
            "rainfall_72h_mm": 31.6,
        },
        "physical_metrics": {
            "elevation_m": 18.0,
            "twi": 8.0,
            "built_up_pct": 45.0,
            "vegetation_pct": 35.0,
            "drain_distance_m": 150.0,
            "drain_density_km_per_km2": 1.2,
        },
        "weather": {},
        "sources": {"model": "Test model", "rainfall_scenario": "Test scenario"},
    }
    values.update(overrides)
    return values


class RecommendationEngineTests(unittest.TestCase):
    def test_location_and_rainfall_inputs_change_recommendations(self):
        low_rain = generate_recommendations(make_input())
        heavy_rain = generate_recommendations(make_input(
            location="Different ward, Chennai",
            flood_probability=72.0,
            risk_classification="CRITICAL HIGH",
            rainfall_scenario={
                "rainfall_1h_mm": 35.0,
                "rainfall_24h_mm": 125.0,
                "rainfall_72h_mm": 210.0,
            },
        ))

        self.assertNotEqual(
            {item["title"] for item in low_rain},
            {item["title"] for item in heavy_rain},
        )
        critical = next(item for item in heavy_rain if item["category"] == "Immediate Risk Alerts")
        self.assertEqual(critical["priority"], "Critical")
        self.assertIn("not confirmation", critical["explanation"])
        self.assertIn("72.0%", " ".join(critical["evidence"]))
        self.assertEqual(critical["location"], "Different ward, Chennai")

    def test_missing_environmental_data_is_reported_not_fabricated(self):
        result = generate_recommendations(make_input(
            physical_metrics={
                "elevation_m": None,
                "twi": None,
                "built_up_pct": None,
                "vegetation_pct": None,
                "drain_distance_m": None,
                "drain_density_km_per_km2": None,
            }
        ))
        drainage = next(item for item in result if item["category"] == "Drainage Improvements")
        self.assertIn("measurement unavailable", drainage["evidence"][0].lower())
        self.assertFalse(any("250.0 m" in evidence for item in result for evidence in item["evidence"]))
        self.assertFalse(any(item["category"] == "Nature-Based Solutions" for item in result))

    def test_site_metrics_personalize_drainage_and_nature_actions(self):
        result = generate_recommendations(make_input(
            location="Lowland ward, Kochi",
            flood_probability=50.0,
            risk_classification="MODERATE VULNERABILITY",
            physical_metrics={
                "elevation_m": 4.0,
                "twi": 12.0,
                "built_up_pct": 82.0,
                "vegetation_pct": 12.0,
                "drain_distance_m": 650.0,
                "drain_density_km_per_km2": 0.2,
            },
        ))
        drainage = next(item for item in result if item["category"] == "Drainage Improvements")
        nature = next(
            item for item in result
            if item["category"] == "Nature-Based Solutions"
            and any("82.0%" in evidence for evidence in item["evidence"])
        )
        storage = next(item for item in result if "temporary storage" in item["title"].lower())

        self.assertEqual(drainage["location"], "Lowland ward, Kochi")
        self.assertIn("650.0 m", " ".join(drainage["evidence"]))
        self.assertIn("12.00", " ".join(nature["evidence"]))
        self.assertIn("82.0%", " ".join(nature["evidence"]))
        self.assertIn("4.0 m", " ".join(storage["evidence"]))

    def test_forecast_and_model_classification_are_used(self):
        result = generate_recommendations(make_input(
            flood_probability=50.0,
            risk_classification="MODERATE VULNERABILITY",
            weather={
                "current_rainfall_mm": 2.0,
                "forecast_24h_rainfall_mm": 70.0,
                "observed_at": "2026-10-26T16:00",
            },
        ))
        forecast = next(item for item in result if "forecast rainfall" in item["title"].lower())
        self.assertEqual(forecast["priority"], "High")
        self.assertIn("70.0 mm", " ".join(forecast["evidence"]))
        immediate = next(item for item in result if item["category"] == "Immediate Risk Alerts")
        self.assertIn("MODERATE VULNERABILITY", " ".join(immediate["evidence"]))

    def test_recommendations_have_required_fields_and_no_duplicate_titles(self):
        result = generate_recommendations(make_input(
            flood_probability=70.0,
            rainfall_scenario={
                "rainfall_1h_mm": 35.0,
                "rainfall_24h_mm": 120.0,
                "rainfall_72h_mm": 190.0,
            },
            shap_evidence=[{
                "feature": "built_up_pct",
                "evidence": "Built-up cover SHAP contribution +0.4 (model log-odds)",
            }],
            protective_shap_evidence=[{
                "feature": "vegetation_pct",
                "evidence": "Vegetation cover SHAP contribution -0.2 (model log-odds)",
            }],
        ))
        titles = [item["title"] for item in result]
        self.assertEqual(len(titles), len(set(titles)))
        for item in result:
            self.assertTrue({
                "category", "title", "explanation", "evidence", "priority",
                "action", "source", "assessed_at", "location",
            }.issubset(item))
            self.assertEqual(item["assessed_at"], "2026-10-26T17:00:00+00:00")

    def test_invalid_model_probability_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_recommendations(make_input(flood_probability=float("nan")))


if __name__ == "__main__":
    unittest.main()
