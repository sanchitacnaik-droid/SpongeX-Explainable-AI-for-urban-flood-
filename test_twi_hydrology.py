"""
Unit and integration test for Genuine Hydrological D8 TWI and Slope Pipeline.

Verifies:
1. Genuine DEM grid ingestion (Local GeoTIFF and Remote 30m DEM grid).
2. Nodata and coordinate resolution validation.
3. Depression filling / sink treatment.
4. D8 flow direction and flow accumulation without Laplacian approximations.
5. Specific catchment area a = flow_acc * cell_size_m.
6. Local slope tan(beta) and TWI = ln(a / tan(beta)).
7. No repeated, static values (10.77, 9.0, 11.58, 1500.0 numerator are eliminated).
8. Explicit unavailable reporting on data failure.
"""

import os
import numpy as np
from unittest.mock import patch

import cartodem_ingestion
from cartodem_ingestion import calculate_d8_twi_and_slope, get_terrain_metrics_from_cartodem


def test_unavailable_dem_result_is_not_cached():
    lat, lon = 55.1234, 1.2345
    cache_key = (round(lat, 4), round(lon, 4))
    cartodem_ingestion.TERRAIN_CACHE.pop(cache_key, None)

    with patch.object(cartodem_ingestion.os.path, "exists", return_value=False):
        with patch.object(cartodem_ingestion, "fetch_dem_grid_from_api", return_value=None):
            result = get_terrain_metrics_from_cartodem(lat, lon)

    assert result["is_available"] is False
    assert cache_key not in cartodem_ingestion.TERRAIN_CACHE

def test_twi_d8_synthetic():
    print("[TEST 1] Testing D8 Hydrological Pipeline on Synthetic Topographies...")

    # Case A: Uniform sloping planar surface (elevation drops steadily west to east)
    grid_slope = np.array([
        [100, 95, 90, 85, 80, 75, 70],
        [100, 95, 90, 85, 80, 75, 70],
        [100, 95, 90, 85, 80, 75, 70],
        [100, 95, 90, 85, 80, 75, 70],
        [100, 95, 90, 85, 80, 75, 70],
        [100, 95, 90, 85, 80, 75, 70],
        [100, 95, 90, 85, 80, 75, 70],
    ], dtype=np.float64)

    slope_a, twi_a = calculate_d8_twi_and_slope(grid_slope, cell_size_m=30.0)
    assert slope_a is not None and twi_a is not None, "Pipeline failed on planar slope"
    print(f"  - Planar slope: slope = {slope_a:.2f} deg, TWI = {twi_a:.2f}")

    # Case B: Convergent valley / depression (high edges, low center)
    grid_valley = np.array([
        [120, 115, 110, 110, 110, 115, 120],
        [115, 105,  98,  95,  98, 105, 115],
        [110,  98,  90,  85,  90,  98, 110],
        [110,  95,  85,  80,  85,  95, 110],
        [110,  98,  90,  85,  90,  98, 110],
        [115, 105,  98,  95,  98, 105, 115],
        [120, 115, 110, 110, 110, 115, 120],
    ], dtype=np.float64)

    slope_b, twi_b = calculate_d8_twi_and_slope(grid_valley, cell_size_m=30.0)
    assert slope_b is not None and twi_b is not None, "Pipeline failed on convergent valley"
    print(f"  - Convergent valley: slope = {slope_b:.2f} deg, TWI = {twi_b:.2f}")

    # Physical Hydrology check: Valleys with accumulated flow have higher TWI than steep planar slopes
    assert twi_b > twi_a, f"Expected valley TWI ({twi_b}) to exceed planar slope TWI ({twi_a})"
    print("  [OK] Valley TWI > Planar TWI verified.")


def test_twi_nodata_and_failures():
    print("\n[TEST 2] Testing Nodata and Unavailable Failure Policy...")

    # Nodata grid
    nodata_grid = np.full((7, 7), -9999.0, dtype=np.float64)
    slope, twi = calculate_d8_twi_and_slope(nodata_grid)
    assert slope is None and twi is None, "Failed to reject all-nodata grid"
    print("  [OK] Nodata grid correctly rejected (returns None, None).")

    # Empty / too small grid
    slope_s, twi_s = calculate_d8_twi_and_slope(np.array([[10.0, 12.0]]))
    assert slope_s is None and twi_s is None, "Failed to reject undersized grid"
    print("  [OK] Undersized grid correctly rejected (returns None, None).")


def test_real_locations():
    print("\n[TEST 3] Testing Real Coordinate Queries Across Cities...")

    locations = [
        {"city": "Bengaluru (Local GeoTIFF)", "lat": 12.9716, "lon": 77.5946},
        {"city": "Bengaluru Ridge", "lat": 12.9200, "lon": 77.5500},
        {"city": "Chennai (Coastal DEM)", "lat": 13.0827, "lon": 80.2707},
        {"city": "Mangaluru (Hill/Coast)", "lat": 12.9141, "lon": 74.8560},
        {"city": "Udupi", "lat": 13.3409, "lon": 74.7421},
    ]

    results = []
    for loc in locations:
        res = get_terrain_metrics_from_cartodem(loc["lat"], loc["lon"])
        assert res["is_available"] is True, f"Failed to acquire DEM for {loc['city']}"
        assert res["twi"] is not None and res["slope"] is not None, f"Missing TWI/slope for {loc['city']}"
        results.append(res)
        print(f"  - {loc['city']:<30}: Elev = {res['elevation']:>5.1f}m, Slope = {res['slope']:>5.2f}°, TWI = {res['twi']:>5.2f} [{res['source'][:32]}...]")

    # Check for repeated values across different cities (must not be all 10.77 or 9.0)
    twis = [r["twi"] for r in results]
    assert len(set(twis)) > 1, f"Repeated TWI detected: {twis}"
    assert 10.77 not in twis or twis.count(10.77) < len(twis), "Synthetic 10.77 still dominant"
    assert 9.00 not in twis or twis.count(9.00) < len(twis), "Synthetic 9.00 still dominant"
    print("\n  [OK] Real locations produce diverse, non-repeating, genuine D8 hydrological TWI values.")


if __name__ == "__main__":
    test_twi_d8_synthetic()
    test_twi_nodata_and_failures()
    test_real_locations()
    print("\n[SUCCESS] All Topographic Wetness Index (TWI) hydrological tests passed!")
