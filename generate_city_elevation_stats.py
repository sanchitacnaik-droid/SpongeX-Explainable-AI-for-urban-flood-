"""
Generate city_elevation_stats.json from the existing master_training_dataset.csv.

This is a fast, offline script that extracts per-city elevation statistics
(mean_elevation + full elevation array) from the already-built training data,
so that app.py can reuse the exact same reference values at prediction time.

Run once after any training dataset rebuild:
    python generate_city_elevation_stats.py
"""
import os
import json
import pandas as pd
import numpy as np

MASTER_CSV = os.path.join("data", "master_training_dataset.csv")
OUTPUT_PATHS = [
    os.path.join("data", "city_elevation_stats.json"),
    os.path.join("models", "city_elevation_stats.json")
]

def main():
    if not os.path.exists(MASTER_CSV):
        print(f"ERROR: {MASTER_CSV} not found. Build the training dataset first.")
        return

    df = pd.read_csv(MASTER_CSV)

    if "city" not in df.columns or "elevation" not in df.columns:
        print("ERROR: master_training_dataset.csv must have 'city' and 'elevation' columns.")
        return

    stats = {}
    for city, group in df.groupby("city"):
        if "location_id" in df.columns:
            unique_elevs = group.drop_duplicates(subset="location_id")["elevation"].dropna().tolist()
        else:
            unique_elevs = group["elevation"].dropna().unique().tolist()

        elevs = [float(e) for e in unique_elevs]
        stats[str(city)] = {
            "mean_elevation": float(np.mean(elevs)),
            "elevations": elevs
        }
        print(f"  {city}: {len(elevs)} locations, mean_elev = {np.mean(elevs):.1f} m")

    for out_path in OUTPUT_PATHS:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"Saved city elevation statistics to {out_path}")

if __name__ == "__main__":
    main()
