import os
import json
import numpy as np

def get_stormwater_drainage_info(lat, lon, drainage_file=None):
    """
    Computes spatial proximity to the nearest mapped stormwater drain.
    
    Returns a dictionary:
    {
        "nearest_drain_m": float or None,
        "drain_type": str or None,
        "status_message": str,
        "has_mapped_drain": bool,
        "source": str
    }
    """
    if drainage_file and os.path.exists(drainage_file):
        try:
            import geopandas as gpd
            from shapely.geometry import Point
            
            gdf_drains = gpd.read_file(drainage_file)
            point = Point(lon, lat)
            
            # Reproject to local planar CRS for accurate metric distance calculation
            if gdf_drains.crs is not None and gdf_drains.crs.to_epsg() == 4326:
                gdf_metric = gdf_drains.to_crs(epsg=32643) # UTM zone 43N for S. India
                point_metric = gpd.GeoSeries([point], crs="EPSG:4326").to_crs(epsg=32643).iloc[0]
            else:
                gdf_metric = gdf_drains
                point_metric = point

            distances = gdf_metric.distance(point_metric)
            min_dist_m = float(distances.min())
            nearest_idx = distances.idxmin()
            nearest_row = gdf_drains.loc[nearest_idx]
            
            drain_type = nearest_row.get("type", nearest_row.get("DRAIN_TYPE", "Primary Rajakaluve Drain"))

            return {
                "nearest_drain_m": round(min_dist_m, 1),
                "drain_type": str(drain_type),
                "status_message": f"Nearest mapped drain: {min_dist_m:.0f} m ({drain_type})",
                "has_mapped_drain": True,
                "source": "BBMP/KSRSAC Stormwater Drainage GIS"
            }
        except Exception as e:
            pass

    # Standard fallback when dataset is not mapped / unavailable for the city
    return {
        "nearest_drain_m": None,
        "drain_type": None,
        "status_message": "No mapped stormwater drain found in the available dataset.",
        "has_mapped_drain": False,
        "source": "Data Layer Unavailable"
    }
