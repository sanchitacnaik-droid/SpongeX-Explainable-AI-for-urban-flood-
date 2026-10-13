import requests

def get_live_weather(lat, lon):
    """
    Fetches real-time current weather metrics from Open-Meteo REST API (No API key required).
    Returns a dictionary:
    {
        "rainfall_mm": float,
        "temperature_c": float,
        "humidity_pct": float,
        "status_message": str,
        "is_available": bool,
        "source": "Open-Meteo REST API (Live)"
    }
    """
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=precipitation,temperature_2m,relative_humidity_2m"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            current = data.get("current", {})
            
            rainfall = float(current.get("precipitation", 0.0))
            temp = float(current.get("temperature_2m", 25.0))
            humidity = float(current.get("relative_humidity_2m", 65.0))
            
            return {
                "rainfall_mm": round(rainfall, 2),
                "temperature_c": round(temp, 1),
                "humidity_pct": round(humidity, 1),
                "status_message": f"Connected: {temp:.1f}°C | {humidity:.0f}% RH | {rainfall:.1f} mm/hr rain",
                "is_available": True,
                "source": "Open-Meteo Live Weather API"
            }
        else:
            return {
                "rainfall_mm": 0.0,
                "temperature_c": 25.0,
                "humidity_pct": 60.0,
                "status_message": f"Service status HTTP {response.status_code} - Data Layer Unavailable",
                "is_available": False,
                "source": "Unavailable"
            }
    except requests.exceptions.Timeout:
        return {
            "rainfall_mm": 0.0,
            "temperature_c": 25.0,
            "humidity_pct": 60.0,
            "status_message": "Live Weather Service Timeout - Network Delay",
            "is_available": False,
            "source": "Unavailable"
        }
    except Exception as e:
        return {
            "rainfall_mm": 0.0,
            "temperature_c": 25.0,
            "humidity_pct": 60.0,
            "status_message": f"Live Weather Error: {str(e)}",
            "is_available": False,
            "source": "Unavailable"
        }

# Backwards compatibility helper
def get_live_bengaluru_rainfall(lat=12.9716, lon=77.5946):
    res = get_live_weather(lat, lon)
    return res["rainfall_mm"], res["status_message"], res["is_available"]