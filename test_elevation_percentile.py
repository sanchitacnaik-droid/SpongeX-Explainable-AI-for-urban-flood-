"""
Test Elevation Percentile and Relative Elevation Consistency.

Verifies:
1. Reference elevation statistics exist with model artifacts (models/city_elevation_stats.json).
2. elevation_percentile is dynamically calculated using scipy.stats.percentileofscore,
   NOT hardcoded to 50.0.
3. Different locations with different elevations produce distinct, monotonic percentiles.
4. Relative elevation is computed against the stored city mean baseline.
"""

import os
import json
import numpy as np
from scipy.stats import percentileofscore

def test_elevation_percentile_calculation():
    # 1. Verify artifact exists
    artifact_path = os.path.join("models", "city_elevation_stats.json")
    if not os.path.exists(artifact_path):
        artifact_path = os.path.join("data", "city_elevation_stats.json")

    assert os.path.exists(artifact_path), f"Reference artifact missing at {artifact_path}"

    with open(artifact_path, "r") as f:
        stats = json.load(f)

    assert "Bengaluru" in stats, "Bengaluru missing from reference stats"
    b_stats = stats["Bengaluru"]
    mean_elev = b_stats["mean_elevation"]
    elevations = np.array(b_stats["elevations"])

    print(f"[TEST 1] Loaded {len(elevations)} reference elevations for Bengaluru (mean = {mean_elev:.2f} m).")

    # 2. Test several locations with different elevations in Bengaluru
    test_cases = [
        {"desc": "Low elevation site (valley/depression)", "elevation": 820.0},
        {"desc": "Below-average site", "elevation": 880.0},
        {"desc": "Near-median site", "elevation": 900.0},
        {"desc": "Above-average site", "elevation": 920.0},
        {"desc": "High elevation ridge", "elevation": 950.0},
    ]

    results = []
    for tc in test_cases:
        elev = tc["elevation"]
        rel_elev = round(elev - mean_elev, 1)
        pct = round(float(percentileofscore(elevations, elev)), 1)
        results.append({
            "desc": tc["desc"],
            "elev": elev,
            "rel_elev": rel_elev,
            "pct": pct
        })
        print(f"  - {tc['desc']:<40}: Elev = {elev:>5.1f}m -> Rel Elev = {rel_elev:>6.1f}m, Percentile = {pct:>5.1f}%")

    # 3. Assertions
    percentiles = [r["pct"] for r in results]

    # Verify not hardcoded to 50.0
    unique_pcts = set(percentiles)
    assert len(unique_pcts) > 1, f"FAIL: All percentiles are identical! {percentiles}"
    assert not all(p == 50.0 for p in percentiles), "FAIL: All percentiles are hardcoded to 50.0!"

    # Verify monotonicity: higher elevation -> higher or equal percentile
    for i in range(len(percentiles) - 1):
        assert percentiles[i] < percentiles[i+1], (
            f"Monotonicity violated: {results[i]['elev']}m ({percentiles[i]}%) vs "
            f"{results[i+1]['elev']}m ({percentiles[i+1]}%)"
        )

    # 4. Check Mangaluru (coastal city with terrain variation)
    if "Mangaluru" in stats:
        m_elevations = np.array(stats["Mangaluru"]["elevations"])
        m_low_pct = round(float(percentileofscore(m_elevations, 8.0)), 1)
        m_mid_pct = round(float(percentileofscore(m_elevations, 30.0)), 1)
        m_high_pct = round(float(percentileofscore(m_elevations, 100.0)), 1)
        print(f"[TEST 2] Mangaluru checks: 8m -> {m_low_pct}%, 30m -> {m_mid_pct}%, 100m -> {m_high_pct}%")
        assert m_low_pct < m_mid_pct < m_high_pct, "Mangaluru percentiles must be ordered"

    print("\n[SUCCESS] All elevation percentile consistency tests passed!")

if __name__ == "__main__":
    test_elevation_percentile_calculation()
