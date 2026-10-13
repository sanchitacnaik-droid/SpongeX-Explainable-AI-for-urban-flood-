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
            current = data.get("current", {})
            
            precip = float(current.get("precipitation", 0.0))
            temp = float(current.get("temperature_2m", 26.5))
            rh = float(current.get("relative_humidity_2m", 78.0))
            
            return {
                "rainfall_mm": precip,
                "temperature_c": temp,
                "humidity_pct": rh,
                "status": "Success",
                "source": "Open-Meteo Live Weather REST API"
            }
    except Exception:
        pass

    return {
        "rainfall_mm": 0.0,
        "temperature_c": 27.0,
        "humidity_pct": 75.0,
        "status": "Offline Fallback",
        "source": "Open-Meteo REST API (Network Delay)"
    }

def get_live_open_meteo_weather(lat, lon):
    """
    Alias wrapper forwarding to get_live_weather for backward compatibility.
    """
    return get_live_weather(lat, lon)