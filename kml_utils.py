import geopandas as gpd
from shapely.geometry import Point

def load_ward_geodataframe(kml_path):
    """Loads KML ward file and ensures the proper Ward Name column is assigned."""
    gdf = gpd.read_file(kml_path, driver="KML")

    # Fix 6: Resolve ExtendedData / Description ward name mapping
    name_candidates = ["KML_FOLDER", "description", "Name", "WARD_NAME", "ward_name"]
    target_col = None
    
    for col in name_candidates:
        if col in gdf.columns:
            target_col = col
            break

    if target_col and target_col != "WARD_NAME":
        gdf["WARD_NAME"] = gdf[target_col].astype(str)
        # Extract Ward Name if stored inside XML description tags
        gdf["WARD_NAME"] = gdf["WARD_NAME"].str.replace(r"<[^>]*>", "", regex=True).str.strip()
    elif "WARD_NAME" not in gdf.columns:
        gdf["WARD_NAME"] = [f"Ward {i+1}" for i in range(len(gdf))]

    return gdf

def is_within_bengaluru_geometry(lat, lon, ward_gdf):
    """Fix 9: Validate exact point containment using BBMP ward boundary polygons."""
    point = Point(lon, lat)
    return ward_gdf.geometry.contains(point).any()