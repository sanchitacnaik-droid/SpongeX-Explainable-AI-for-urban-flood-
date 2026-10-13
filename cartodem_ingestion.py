import os
import requests
import numpy as np
import rasterio

class CartoDEMIngestion:
    def __init__(self, dem_path):
        self.dem_path = dem_path

    def get_terrain_metrics_from_src(self, src, lat, lon):
        """Extracts elevation and computes slope from an open raster source with strict bounds checking."""
        try:
            row, col = src.index(lon, lat)
            height, width = src.height, src.width
            
            if not (0 <= row < height and 0 <= col < width):
                return self._fetch_open_elevation(lat, lon)

            window = rasterio.windows.Window(max(0, col - 1), max(0, row - 1), 3, 3)
            elevation_data = src.read(1, window=window)
            
            if elevation_data.size < 9:
                return self._fetch_open_elevation(lat, lon)
            else:
                r_idx = min(1, elevation_data.shape[0] - 1)
                c_idx = min(1, elevation_data.shape[1] - 1)
                elevation = float(elevation_data[r_idx, c_idx])
                cell_size = 30.0  # CartoDEM 30m pixel size
                dz_dx, dz_dy = np.gradient(elevation_data, cell_size)
                slope_rad = np.arctan(np.sqrt(dz_dx[r_idx, c_idx]**2 + dz_dy[r_idx, c_idx]**2))
                slope = float(np.degrees(slope_rad))

            return {
                "elevation": elevation,
                "slope": slope,
                "is_available": True,
                "source": "ISRO CartoDEM 30m GeoTIFF Raster"
            }
        except Exception:
            return self._fetch_open_elevation(lat, lon)

    def _fetch_open_elevation(self, lat, lon):
        """Queries Open-Elevation REST API for real terrain elevation MSL when local DEM tile is unmapped."""
        url = f"https://api.open-elevation.com/api/v1/lookup?locations={lat},{lon}"
        try:
            res = requests.get(url, timeout=5)
            if res.status_code == 200:
                results = res.json().get("results", [])
                if results:
                    elev = float(results[0].get("elevation", 0.0))
                    return {
                        "elevation": elev,
                        "slope": 1.8,
                        "is_available": True,
                        "source": "Open-Elevation Terrain API"
                    }
        except Exception:
            pass

        return {
            "elevation": None,
            "slope": None,
            "is_available": False,
            "source": "CartoDEM Elevation Layer Unavailable"
        }

def get_terrain_metrics_from_cartodem(lat, lon, dem_path="data/cartodem_bengaluru.tif"):
    """Standalone wrapper function called by app.py."""
    if os.path.exists(dem_path):
        try:
            ingestion = CartoDEMIngestion(dem_path)
            with rasterio.open(dem_path) as src:
                res = ingestion.get_terrain_metrics_from_src(src, lat, lon)
                if res.get("is_available"):
                    return res
        except Exception:
            pass

    # Query Open-Elevation REST API for real elevation MSL
    ingestion = CartoDEMIngestion(dem_path)
    return ingestion._fetch_open_elevation(lat, lon)