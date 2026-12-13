from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
from http_client import CachedClient

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

HOURLY_VARS = [
    "wind_speed_10m",
    "wind_gusts_10m",
    "wind_direction_10m",
    "wind_speed_80m",
    "temperature_2m",
    "pressure_msl",
]

MODEL_PROFILES = {
    "gfs": {"api_model": "gfs_global", "forecast_days": 5, "default_chunk_days": 90},
    "hrrr": {"api_model": "ncep_hrrr_conus", "forecast_days": 2, "default_chunk_days": 45},
}


def _parse_multi_location_payload(payload, stations: list[dict], model_key: str) -> pd.DataFrame:
    items = payload if isinstance(payload, list) else [payload]
    frames = []
    for st, item in zip(stations, items):
        hourly = (item or {}).get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            continue
        df = pd.DataFrame(
            {
                "station_id": st["id"],
                "nwp_model": model_key,
                "hour_utc": pd.to_datetime(times, utc=True, errors="coerce"),
                "nwp_speed_10m": pd.to_numeric(hourly.get("wind_speed_10m"), errors="coerce"),
                "nwp_gust_10m": pd.to_numeric(hourly.get("wind_gusts_10m"), errors="coerce"),
                "nwp_dir_10m": pd.to_numeric(hourly.get("wind_direction_10m"), errors="coerce"),
                "nwp_speed_80m": pd.to_numeric(hourly.get("wind_speed_80m"), errors="coerce"),
                "nwp_temp_2m": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
                "nwp_mslp": pd.to_numeric(hourly.get("pressure_msl"), errors="coerce"),
            }
        ).dropna(subset=["hour_utc"])
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["station_id", "hour_utc"], keep="last")
        .sort_values(["station_id", "hour_utc"])
        .reset_index(drop=True)
    )


def sync_historical_nwp(
    stations: list[dict],
    model_key: str,
    days_back: int = 365,
    chunk_days: int | None = None,
    out_path: str | None = None,
) -> pd.DataFrame:
    """Batched multi-station historical forecast sync (1 HTTP call per chunk for all stations)."""
    key = model_key.strip().lower()
    if key not in MODEL_PROFILES:
        raise ValueError(f"Unsupported model_key '{model_key}'.")
    prof = MODEL_PROFILES[key]
    eff_chunk_days = int(prof["default_chunk_days"] if chunk_days is None else min(chunk_days, prof["default_chunk_days"]))

    out_file = Path(out_path or f"data/nwp_{key}_hist.parquet")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    client = CachedClient(min_delay_s=1.5, timeout_s=120.0, label=f"{key.upper()}_HIST")

    end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    target_start = end_dt - timedelta(days=max(1, int(days_back)))

    existing = pd.DataFrame()
    if out_file.exists():
        try:
            existing = pd.read_parquet(out_file)
            existing["hour_utc"] = pd.to_datetime(existing["hour_utc"], utc=True, errors="coerce")
        except Exception:
            existing = pd.DataFrame()

    stids = {s["id"] for s in stations}
    existing_sids = set(existing["station_id"].unique()) if not existing.empty else set()
    missing_sids = stids - existing_sids

    if not existing.empty and not missing_sids:
        have_min = existing["hour_utc"].min()
        have_max = existing["hour_utc"].max()
        fetch_ranges = []
        if have_min > target_start + timedelta(days=2):
            fetch_ranges.append((target_start, have_min.to_pydatetime()))
        if have_max < end_dt - timedelta(days=1):
            fetch_ranges.append((have_max.to_pydatetime(), end_dt))
    else:
        fetch_ranges = [(target_start, end_dt)]

    lats = ",".join(str(s["lat"]) for s in stations)
    lons = ",".join(str(s["lon"]) for s in stations)
    parts = [existing] if not existing.empty else []

    for rng_start, rng_end in fetch_ranges:
        cur = rng_start
        while cur < rng_end:
            nxt = min(cur + timedelta(days=eff_chunk_days), rng_end)
            params = {
                "latitude": lats,
                "longitude": lons,
                "start_date": cur.strftime("%Y-%m-%d"),
                "end_date": nxt.strftime("%Y-%m-%d"),
                "models": prof["api_model"],
                "hourly": ",".join(HOURLY_VARS),
                "wind_speed_unit": "mph",
                "temperature_unit": "fahrenheit",
                "timezone": "UTC",
            }
            print(
                f"[{key.upper()}_HIST] Batched fetch {len(stations)} stations "
                f"({cur.strftime('%Y-%m-%d')}..{nxt.strftime('%Y-%m-%d')})...",
                flush=True,
            )
            payload = client.get_json(HIST_FORECAST_URL, params=params)
            part = _parse_multi_location_payload(payload, stations, key)
            if not part.empty:
                parts.append(part)
            cur = nxt

    if not parts:
        raise RuntimeError(f"No historical NWP data returned for {key}.")

    full = (
        pd.concat(parts, ignore_index=True)
        .dropna(subset=["hour_utc"])
        .drop_duplicates(subset=["station_id", "hour_utc"], keep="last")
    )
    full = full[full["station_id"].isin(stids)]
    full = full[full["hour_utc"] >= target_start].sort_values(["station_id", "hour_utc"]).reset_index(drop=True)
    full.to_parquet(out_file, index=False)
    print(
        f"[{key.upper()}_HIST] Saved {len(full)} hourly rows -> {out_file} "
        f"(net_calls={client.net_calls}, cache_hits={client.cache_hits})",
        flush=True,
    )
    return full


def fetch_live_nwp(stations: list[dict], model_key: str, past_days: int = 1) -> pd.DataFrame:
    """Single batched call for live forecast + past_days=1 (enables live residual calculation)."""
    key = model_key.strip().lower()
    prof = MODEL_PROFILES[key]
    client = CachedClient(min_delay_s=1.0, timeout_s=60.0, label=f"{key.upper()}_LIVE")

    params = {
        "latitude": ",".join(str(s["lat"]) for s in stations),
        "longitude": ",".join(str(s["lon"]) for s in stations),
        "models": prof["api_model"],
        "hourly": ",".join(HOURLY_VARS),
        "past_days": int(past_days),
        "forecast_days": int(prof["forecast_days"]),
        "wind_speed_unit": "mph",
        "temperature_unit": "fahrenheit",
        "timezone": "UTC",
    }
    payload = client.get_json(FORECAST_URL, params=params, bypass_cache=True)
    df = _parse_multi_location_payload(payload, stations, key)
    if df.empty:
        raise RuntimeError(f"No live forecast rows returned for {key}.")

    now_hr = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    lead_h = (df["hour_utc"] - now_hr).dt.total_seconds() / 3600.0
    df["forecast_lead_hours"] = lead_h.clip(-24.0, 120.0)
    print(f"[{key.upper()}_LIVE] Fetched {len(df)} hourly rows for {len(stations)} stations in 1 call.", flush=True)
    return df
