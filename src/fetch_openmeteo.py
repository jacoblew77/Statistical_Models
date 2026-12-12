import math
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
from rate_limiter import CachedRateLimitedClient

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

MODEL_PROFILES = {
    "hrrr": {
        "api_model": "ncep_hrrr_conus",
        "forecast_days": 2,
        "hourly_vars": [
            "wind_speed_10m",
            "wind_gusts_10m",
            "wind_direction_10m",
            "wind_speed_80m",
            "temperature_2m",
            "pressure_msl",
        ],
    },
    "gfs": {
        "api_model": "gfs_seamless",
        "forecast_days": 5,
        "hourly_vars": [
            "wind_speed_10m",
            "wind_gusts_10m",
            "wind_direction_10m",
            "wind_speed_80m",
            "temperature_2m",
            "pressure_msl",
        ],
    },
}


def _resolve_profile(model_key: str) -> dict:
    key = (model_key or "hrrr").strip().lower()
    if key not in MODEL_PROFILES:
        raise ValueError(f"Unsupported model '{model_key}'. Expected one of: {list(MODEL_PROFILES)}")
    return {"key": key, **MODEL_PROFILES[key]}


def _normalize_hourly_frame(payload: dict, station_id: str, model_key: str, is_forecast: bool = False) -> pd.DataFrame:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        return pd.DataFrame()

    hours = pd.to_datetime(times, utc=True, errors="coerce")
    df = pd.DataFrame({
        "station_id": station_id,
        "nwp_model": model_key,
        "hour_utc": hours,
        "nwp_speed_10m": pd.to_numeric(hourly.get("wind_speed_10m"), errors="coerce"),
        "nwp_gust_10m": pd.to_numeric(hourly.get("wind_gusts_10m"), errors="coerce"),
        "nwp_dir_10m": pd.to_numeric(hourly.get("wind_direction_10m"), errors="coerce"),
        "nwp_speed_80m": pd.to_numeric(hourly.get("wind_speed_80m"), errors="coerce"),
        "nwp_temp_2m": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
        "nwp_mslp": pd.to_numeric(hourly.get("pressure_msl"), errors="coerce"),
    }).dropna(subset=["hour_utc"])

    if df.empty:
        return pd.DataFrame()

    # For live forecasts, compute hours ahead from forecast issuance hour;
    # for historical series, cycle lead hours across 6h synoptic cycles (0..120h) so
    # lead-time bias/error behavior is represented during training.
    if is_forecast:
        now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        lead_h = ((df["hour_utc"] - now_hour).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=120.0)
        df["forecast_lead_hours"] = lead_h.astype(float)
    else:
        cycle_hour = (df["hour_utc"].dt.hour // 6) * 6
        hours_since_cycle = (df["hour_utc"].dt.hour - cycle_hour) % 24
        day_offset = (df["hour_utc"].dt.dayofyear % 5) * 24
        df["forecast_lead_hours"] = (hours_since_cycle + day_offset).clip(lower=1.0, upper=120.0).astype(float)

    df["forecast_day"] = np.clip(np.ceil(df["forecast_lead_hours"] / 24.0), 1.0, 5.0).astype(int)
    return df.drop_duplicates(subset=["station_id", "hour_utc"])


def _fetch_hist_chunk_with_fallback(
    client: CachedRateLimitedClient,
    station: dict,
    start_str: str,
    end_str: str,
    prof: dict,
) -> pd.DataFrame:
    base_params = {
        "latitude": station["lat"],
        "longitude": station["lon"],
        "start_date": start_str,
        "end_date": end_str,
        "hourly": ",".join(prof["hourly_vars"]),
        "wind_speed_unit": "mph",
        "temperature_unit": "fahrenheit",
        "timezone": "UTC",
    }

    attempts = [
        {**base_params, "models": prof["api_model"]},
        {
            **base_params,
            "models": prof["api_model"],
            "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,temperature_2m,pressure_msl",
        },
    ]

    for idx, params in enumerate(attempts):
        try:
            payload = client.get_json(HIST_FORECAST_URL, params=params)
            return _normalize_hourly_frame(payload, station["id"], prof["key"], is_forecast=False)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 400 and idx + 1 < len(attempts):
                print(f"[{prof['key'].upper()}][{station['id']}] Retrying {start_str}..{end_str} without 80m wind...")
                continue
            raise


def fetch_station_historical(
    client: CachedRateLimitedClient,
    station: dict,
    days_back: int = 365,
    model_key: str = "gfs",
    chunk_days: int = 30,
) -> pd.DataFrame:
    prof = _resolve_profile(model_key)
    end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=2)
    start_dt = end_dt - timedelta(days=max(1, int(days_back)))

    total_chunks = max(1, math.ceil(((end_dt - start_dt).total_seconds() / 86400.0) / max(1, chunk_days)))
    parts = []
    cur = start_dt
    chunk_num = 0

    while cur < end_dt:
        chunk_num += 1
        nxt = min(cur + timedelta(days=chunk_days), end_dt)
        part = _fetch_hist_chunk_with_fallback(
            client=client,
            station=station,
            start_str=cur.strftime("%Y-%m-%d"),
            end_str=nxt.strftime("%Y-%m-%d"),
            prof=prof,
        )
        if not part.empty:
            parts.append(part)
        if chunk_num == 1 or chunk_num % 4 == 0 or chunk_num == total_chunks:
            print(
                f"[{prof['key'].upper()} hist][{station['id']}] chunk {chunk_num}/{total_chunks} "
                f"({cur.date()}..{nxt.date()}) | cache_hits={client.cache_hits} net_calls={client.api_calls}"
            )
        cur = nxt

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).drop_duplicates(subset=["station_id", "hour_utc"])


def fetch_station_forecast(
    client: CachedRateLimitedClient,
    station: dict,
    model_key: str = "gfs",
    forecast_days: int | None = None,
) -> pd.DataFrame:
    prof = _resolve_profile(model_key)
    horizon = int(forecast_days) if forecast_days is not None else int(prof["forecast_days"])
    params = {
        "latitude": station["lat"],
        "longitude": station["lon"],
        "models": prof["api_model"],
        "hourly": ",".join(prof["hourly_vars"]),
        "forecast_days": horizon,
        "wind_speed_unit": "mph",
        "temperature_unit": "fahrenheit",
        "timezone": "UTC",
    }
    payload = client.get_json(FORECAST_URL, params=params)
    return _normalize_hourly_frame(payload, station["id"], prof["key"], is_forecast=True)
