import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

def get_retry_session():
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    session.mount("http://", HTTPAdapter(max_retries=retries))
    return session

def get_live_weather(lat, lon):
    """
    Fetches real-time weather metrics from Open-Meteo REST API with HTTP Retry Session.
    """
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,precipitation&forecast_days=1"
    session = get_retry_session()
    
    try:
        res = session.get(url, timeout=5)
        if res.status_code == 200:
            data = res.json()
            current = data.get("current")
            if current and isinstance(current, dict):
                precip = current.get("precipitation")
                temp = current.get("temperature_2m")
                rh = current.get("relative_humidity_2m")

                # Validate fields strictly without invented defaults
                precip_val = float(precip) if precip is not None else None
                temp_val = float(temp) if temp is not None else None
                rh_val = float(rh) if rh is not None else None

                return {
                    "rainfall_mm": precip_val,
                    "temperature_c": temp_val,
                    "humidity_pct": rh_val,
                    "status": "Success" if (temp_val is not None and precip_val is not None) else "Partial Data",
                    "source": "Open-Meteo Live Weather REST API"
                }
            else:
                return {
                    "rainfall_mm": None,
                    "temperature_c": None,
                    "humidity_pct": None,
                    "status": "Unavailable",
                    "source": "Open-Meteo REST API",
                    "error": "Missing 'current' weather block in API response"
                }
        else:
            return {
                "rainfall_mm": None,
                "temperature_c": None,
                "humidity_pct": None,
                "status": "Unavailable",
                "source": "Open-Meteo REST API",
                "error": f"HTTP {res.status_code}"
            }
    except Exception as e:
        return {
            "rainfall_mm": None,
            "temperature_c": None,
            "humidity_pct": None,
            "status": "Unavailable",
            "source": "Open-Meteo REST API",
            "error": str(e)
        }

def get_live_open_meteo_weather(lat, lon):
    """
    Alias wrapper forwarding to get_live_weather for backward compatibility.
    """
    return get_live_weather(lat, lon)