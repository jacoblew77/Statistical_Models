from datetime import date, timedelta
import pandas as pd
from rate_limiter import CachedRateLimitedClient

OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_station_forecast(
    client: CachedRateLimitedClient,
    station: dict,
    models: str = "hrrr_conus,gfs_seamless",
    forecast_days: int = 3,
) -> pd.DataFrame:
    params = {
        "latitude": station["lat"],
        "longitude": station["lon"],
        "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,wind_speed_80m,temperature_2m,pressure_msl",
        "models": models,
        "wind_speed_unit": "mph",
        "temperature_unit": "fahrenheit",
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    data = client.get_json(OPENMETEO_FORECAST_URL, params=params)
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return pd.DataFrame()

    return pd.DataFrame({
        "station_id": station["id"],
        "hour_utc": pd.to_datetime(times, utc=True),
        "nwp_speed_10m": hourly.get("wind_speed_10m"),
        "nwp_gust_10m": hourly.get("wind_gusts_10m"),
        "nwp_dir_10m": hourly.get("wind_direction_10m"),
        "nwp_speed_80m": hourly.get("wind_speed_80m"),
        "nwp_temp_2m": hourly.get("temperature_2m"),
        "nwp_mslp": hourly.get("pressure_msl"),
    })


def fetch_station_historical(
    client: CachedRateLimitedClient,
    station: dict,
    days_back: int = 60,
) -> pd.DataFrame:
    end_d = date.today() - timedelta(days=2)
    start_d = end_d - timedelta(days=days_back)
    params = {
        "latitude": station["lat"],
        "longitude": station["lon"],
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,temperature_2m,pressure_msl",
        "wind_speed_unit": "mph",
        "temperature_unit": "fahrenheit",
        "timezone": "UTC",
    }
    data = client.get_json(OPENMETEO_ARCHIVE_URL, params=params)
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return pd.DataFrame()

    return pd.DataFrame({
        "station_id": station["id"],
        "hour_utc": pd.to_datetime(times, utc=True),
        "nwp_speed_10m": hourly.get("wind_speed_10m"),
        "nwp_gust_10m": hourly.get("wind_gusts_10m"),
        "nwp_dir_10m": hourly.get("wind_direction_10m"),
        "nwp_temp_2m": hourly.get("temperature_2m"),
        "nwp_mslp": hourly.get("pressure_msl"),
    })
