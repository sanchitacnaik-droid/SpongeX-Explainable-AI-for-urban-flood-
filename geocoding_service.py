import requests

def search_address_location(query_text):
    """
    Geocodes an address or landmark query using OpenStreetMap Nominatim API.
    Returns a list of matching locations:
    [
        {
            "display_name": str,
            "lat": float,
            "lon": float,
            "type": str
        }, ...
    ]
    """
    if not query_text or len(query_text.strip()) < 2:
        return []
    
    headers = {
        "User-Agent": "SpongeX-Urban-Planner/2.0 (contact@spongex.org)"
    }
    url = f"https://nominatim.openstreetmap.org/search?q={requests.utils.quote(query_text)}&format=json&limit=5&countrycodes=in"
    
    try:
        res = requests.get(url, headers=headers, timeout=5)
        if res.status_code == 200:
            results = res.json()
            matches = []
            for item in results:
                try:
                    matches.append({
                        "display_name": item.get("display_name", query_text),
                        "lat": float(item["lat"]),
                        "lon": float(item["lon"]),
                        "type": item.get("type", "location")
                    })
                except (KeyError, ValueError):
                    continue
            return matches
    except Exception:
        pass
        
    return []
