"""
Unit test to verify that the application and pipeline do NOT invent physical inputs.

Verifies:
1. Missing physical features (None) are detected and flagged.
2. Prediction halts with an explicit error when physical data is missing.
3. Genuinely 0.0 values (e.g. drain_density = 0.0, water_pct = 0.0) are NOT treated as None.
4. No fallback defaults (10.0, 1.5, 7.5, 250.0) are substituted when physical data is absent.
"""

from risk_model import MODEL_FEATURES, predict_risk

def test_missing_features_raise_error():
    # Construct a feature dict missing elevation and twi
    incomplete_features = {
        "rainfall_1h": 25.0,
        "rainfall_6h": 50.0,
        "rainfall_24h": 120.0,
        "rainfall_48h": 150.0,
        "rainfall_72h": 180.0,
        "elevation": None,  # MISSING
        "relative_elevation": 2.5,
        "elevation_percentile": 50.0,
        "slope": 1.5,
        "twi": None,        # MISSING
        "built_up_pct": 75.0,
        "vegetation_pct": 20.0,
        "water_pct": 5.0,
        "drain_distance_m": 200.0,
        "drain_density": 0.02,
    }

    try:
        predict_risk(incomplete_features)
        assert False, "FAIL: predict_risk should have raised ValueError for missing features!"
    except ValueError as e:
        print("[TEST 1 PASSED] Missing features properly blocked:", e)
        assert "elevation" in str(e)
        assert "twi" in str(e)

def test_genuinely_zero_features_allowed():
    # Valid physical features where some attributes are genuinely 0.0
    valid_zero_features = {
        "rainfall_1h": 0.0,
        "rainfall_6h": 0.0,
        "rainfall_24h": 0.0,
        "rainfall_48h": 0.0,
        "rainfall_72h": 0.0,
        "elevation": 15.0,
        "relative_elevation": -2.0,
        "elevation_percentile": 40.0,
        "slope": 0.5,
        "twi": 8.0,
        "built_up_pct": 80.0,
        "vegetation_pct": 20.0,
        "water_pct": 0.0,       # Genuinely 0.0% water bodies
        "drain_distance_m": 1000.0,
        "drain_density": 0.0,   # Genuinely 0.0 density (no drains mapped)
    }

    prob = predict_risk(valid_zero_features)
    assert prob is not None, "FAIL: predict_risk failed on legitimate 0.0 physical values"
    print(f"[TEST 2 PASSED] Genuinely zero physical values accepted -> Predicted Risk = {prob}%")

if __name__ == "__main__":
    test_missing_features_raise_error()
    test_genuinely_zero_features_allowed()
    print("\n[SUCCESS] No invented inputs validation tests passed!")
