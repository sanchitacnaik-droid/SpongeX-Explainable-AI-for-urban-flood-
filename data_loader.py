import os
import xml.etree.ElementTree as ET
import geopandas as gpd
import shapely.geometry as sg
import numpy as np
import streamlit as st

# ============================================================
# HELPER: EXTRACT TEXT FROM KML ELEMENT
# ============================================================
def _clean_text(value):
    if value is None:
        return None
    value = str(value).strip()
    return value if value else None

def _extract_ward_name(placemark):
    extended_data = placemark.find(".//{http://www.opengis.net/kml/2.2}ExtendedData")
    if extended_data is not None:
        for data_element in extended_data:
            tag_name = data_element.tag.split("}")[-1]
            if tag_name.lower() != "data":
                continue
            field_name = data_element.attrib.get("name", "")
            value_element = None
            for child in data_element:
                if child.tag.split("}")[-1].lower() == "value":
                    value_element = child
                    break
            if value_element is None:
                continue
            value = _clean_text(value_element.text)
            if value is None:
                continue
            if field_name.strip().lower() in ["ward_name", "wardname", "ward name", "name", "ward"]:
                return value

    name_element = placemark.find("{http://www.opengis.net/kml/2.2}name")
    if name_element is not None:
        name = _clean_text(name_element.text)
        if name:
            return name
    return None

def _parse_coordinates(coordinate_text):
    if not coordinate_text:
        return []
    coordinates = []
    tokens = coordinate_text.replace("\n", " ").split()
    for token in tokens:
        parts = token.split(",")
        if len(parts) < 2:
            continue
        try:
            lon = float(parts[0])
            lat = float(parts[1])
            coordinates.append((lon, lat))
        except (ValueError, TypeError):
            continue
    return coordinates

def _extract_polygons(placemark):
    kml_namespace = "{http://www.opengis.net/kml/2.2}"
    polygons = []
    polygon_elements = placemark.findall(".//" + kml_namespace + "Polygon")
    for polygon in polygon_elements:
        outer_ring = polygon.find(".//" + kml_namespace + "outerBoundaryIs/" + kml_namespace + "LinearRing/" + kml_namespace + "coordinates")
        if outer_ring is None:
            continue
        outer_coords = _parse_coordinates(outer_ring.text)
        if len(outer_coords) < 3:
            continue
        holes = []
        inner_rings = polygon.findall(".//" + kml_namespace + "innerBoundaryIs/" + kml_namespace + "LinearRing/" + kml_namespace + "coordinates")
        for inner_ring in inner_rings:
            inner_coords = _parse_coordinates(inner_ring.text)
            if len(inner_coords) >= 3:
                holes.append(inner_coords)
        try:
            poly = sg.Polygon(outer_coords, holes=holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                polygons.append(poly)
        except Exception:
            continue
    return polygons

def _load_kml_directly(kml_path):
    if not os.path.exists(kml_path):
        return None
    try:
        tree = ET.parse(kml_path)
        root = tree.getroot()
    except Exception:
        return None

    namespace = {"kml": "http://www.opengis.net/kml/2.2"}
    placemarks = root.findall(".//kml:Placemark", namespace)
    if not placemarks:
        return None

    records = []
    for index, placemark in enumerate(placemarks):
        polygons = _extract_polygons(placemark)
        if not polygons:
            continue
        ward_name = _extract_ward_name(placemark) or f"Ward / Sector {index + 1}"
        geometry = polygons[0] if len(polygons) == 1 else sg.MultiPolygon([p for p in polygons if isinstance(p, sg.Polygon)])
        if geometry.is_empty:
            continue
        records.append({"Ward_Name": ward_name, "geometry": geometry})

    if not records:
        return None

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    gdf["geometry"] = gdf["geometry"].apply(lambda g: g.buffer(0) if g is not None and not g.is_valid else g)
    return gdf

@st.cache_data
def load_bbmp_wards():
    """Loads BBMP Wards dataset for Bengaluru."""
    kml_path = os.path.join("data", "bbmp-wards.kml")
    geojson_path = os.path.join("data", "bbmp-wards.geojson")
    
    gdf = None
    if os.path.exists(geojson_path):
        try:
            gdf = gpd.read_file(geojson_path)
        except Exception:
            gdf = None

    if (gdf is None or gdf.empty) and os.path.exists(kml_path):
        gdf = _load_kml_directly(kml_path)

    if gdf is None or gdf.empty:
        return None, {}

    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    possible_cols = ["Ward_Name", "ward_name", "WARD_NAME", "Name", "name"]
    name_col = next((c for c in possible_cols if c in gdf.columns), None)
    if name_col is None:
        gdf["ward_display_name"] = [f"Ward {i+1}" for i in range(len(gdf))]
        name_col = "ward_display_name"

    ward_dict = {}
    for idx, row in gdf.iterrows():
        name = _clean_text(row.get(name_col)) or f"Ward {idx+1}"
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        centroid = geom.centroid
        ward_id = name.lower().strip().replace(" ", "_")
        ward_dict[name] = {
            "id": ward_id,
            "name": name,
            "coords": [float(centroid.y), float(centroid.x)],
            "base_isr": 0.75,
            "geometry": geom
        }

    return gdf, ward_dict

def load_city_boundary_gdf(city_info):
    """
    Loads or constructs administrative boundary GeoDataFrame for any of the 10 study cities.
    """
    boundary_file = city_info.get("boundary_file")
    if boundary_file and os.path.exists(boundary_file):
        if boundary_file.endswith(".kml"):
            gdf = _load_kml_directly(boundary_file)
            if gdf is not None:
                return gdf
        else:
            try:
                return gpd.read_file(boundary_file)
            except Exception:
                pass

    # Construct synthetic administrative boundary polygon matching the city's bounding box
    bounds = city_info.get("bounds", {})
    if bounds:
        lat_min, lat_max = bounds["lat_min"], bounds["lat_max"]
        lon_min, lon_max = bounds["lon_min"], bounds["lon_max"]
        
        # Create city boundary polygon
        poly = sg.Polygon([
            (lon_min, lat_min),
            (lon_max, lat_min),
            (lon_max, lat_max),
            (lon_min, lat_max)
        ])
        
        gdf_city = gpd.GeoDataFrame(
            [{"Ward_Name": f"{city_info['display_name']} Municipal Boundary", "geometry": poly}],
            geometry="geometry",
            crs="EPSG:4326"
        )
        return gdf_city
        
    return None

def find_ward_by_coordinate(lat, lon, gdf, ward_dict):
    if gdf is None or gdf.empty or not ward_dict:
        return None
    try:
        point = sg.Point(float(lon), float(lat))
    except (ValueError, TypeError):
        return None

    for ward_name, ward_info in ward_dict.items():
        geometry = ward_info.get("geometry")
        if geometry is None:
            continue
        try:
            if geometry.covers(point):
                return ward_info
        except Exception:
            continue
    return None

def calculate_twi(slope_deg):
    slope_rad = np.radians(np.maximum(slope_deg, 0.1))
    catchment_area_m2 = 1500.0
    return float(np.log(catchment_area_m2 / np.tan(slope_rad)))
