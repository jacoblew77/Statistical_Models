from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import requests
from http_client import CachedClient

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

CORE_VARS = [
    "wind_speed_10m",
    "wind_gusts_10m",
    "wind_direction_10m",
    "wind_speed_80m",
    "temperature_2m",
    "pressure_msl",
]

UPPER_AIR_VARS = [
    "boundary_layer_height",
    "cape",
    "wind_speed_850hPa",
    "wind_direction_850hPa",
    "temperature_850hPa",
    "wind_speed_700hPa",
    "wind_direction_700hPa",
    "temperature_700hPa",
    "relative_humidity_700hPa",
    "geopotential_height_700hPa",
    "wind_speed_600hPa",
    "wind_direction_600hPa",
    "temperature_600hPa",
    "wind_speed_500hPa",
    "wind_direction_500hPa",
    "temperature_500hPa",
    "geopotential_height_500hPa",
]

ALL_HOURLY_VARS = CORE_VARS + UPPER_AIR_VARS

VAR_TO_COL = {
    "wind_speed_10m": "nwp_speed_10m",
    "wind_gusts_10m": "nwp_gust_10m",
    "wind_direction_10m": "nwp_dir_10m",
    "wind_speed_80m": "nwp_speed_80m",
    "temperature_2m": "nwp_temp_2m",
    "pressure_msl": "nwp_mslp",
    "boundary_layer_height": "nwp_pbl_h_m",
    "cape": "nwp_cape",
    "wind_speed_850hPa": "nwp_wspd_850",
    "wind_direction_850hPa": "nwp_wdir_850",
    "temperature_850hPa": "nwp_temp_850",
    "wind_speed_700hPa": "nwp_wspd_700",
    "wind_direction_700hPa": "nwp_wdir_700",
    "temperature_700hPa": "nwp_temp_700",
    "relative_humidity_700hPa": "nwp_rh_700",
    "geopotential_height_700hPa": "nwp_gph_700",
    "wind_speed_600hPa": "nwp_wspd_600",
    "wind_direction_600hPa": "nwp_wdir_600",
    "temperature_600hPa": "nwp_temp_600",
    "wind_speed_500hPa": "nwp_wspd_500",
    "wind_direction_500hPa": "nwp_wdir_500",
    "temperature_500hPa": "nwp_temp_500",
    "geopotential_height_500hPa": "nwp_gph_500",
}

MODEL_PROFILES = {
    "gfs": {
        "api_model": "gfs_global",
        "forecast_days": 5,
        "default_chunk_days": 90,
        "meta_urls": [
            "https://api.open-meteo.com/data/ncep_gfs013/static/meta.json",
            "https://api.open-meteo.com/data/ncep_gfs025/static/meta.json",
        ],
    },
    "hrrr": {
        "api_model": "ncep_hrrr_conus",
        "forecast_days": 2,
        "default_chunk_days": 45,
        "meta_urls": [
            "https://api.open-meteo.com/data/ncep_hrrr_conus/static/meta.json",
        ],
    },
}


def fetch_model_run_metadata(model_key: str) -> dict:
    """Fetch the latest Open-Meteo model initialization timestamp (best-effort, never fails pipeline)."""
    key = model_key.strip().lower()
    prof = MODEL_PROFILES[key]
    for url in prof.get("meta_urls", []):
        try:
            resp = requests.get(url, timeout=12)
            if resp.status_code != 200:
                continue
            meta = resp.json()
            init_ts = meta.get("last_run_initialisation_time")
            avail_ts = meta.get("last_run_availability_time")
            if init_ts:
                init_dt = datetime.fromtimestamp(int(init_ts), tz=timezone.utc)
                avail_dt = datetime.fromtimestamp(int(avail_ts), tz=timezone.utc) if avail_ts else None
                info = {
                    "model_key": key,
                    "api_model": prof["api_model"],
                    "run_init_utc": init_dt.isoformat(),
                    "run_cycle_z": f"{init_dt.strftime('%H')}Z",
                    "run_available_utc": avail_dt.isoformat() if avail_dt else None,
                }
                print(
                    f"[{key.upper()}_META] Active run: {info['run_cycle_z']} ({info['run_init_utc']})",
                    flush=True,
                )
                return info
        except Exception:
            continue
    return {"model_key": key, "api_model": prof["api_model"], "run_init_utc": None, "run_cycle_z": None}


def _parse_multi_location_payload(payload, stations: list[dict], model_key: str) -> pd.DataFrame:
    items = payload if isinstance(payload, list) else [payload]
    frames = []
    for st, item in zip(stations, items):
        hourly = (item or {}).get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            continue
        data = {
            "station_id": st["id"],
            "nwp_model": model_key,
            "hour_utc": pd.to_datetime(times, utc=True, errors="coerce"),
        }
        for api_var, col_name in VAR_TO_COL.items():
            if api_var in hourly:
                data[col_name] = pd.to_numeric(hourly.get(api_var), errors="coerce")
        frames.append(pd.DataFrame(data).dropna(subset=["hour_utc"]))

    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["station_id", "hour_utc"], keep="last")
        .sort_values(["station_id", "hour_utc"])
        .reset_index(drop=True)
    )


def _fetch_with_var_fallback(
    client: CachedClient,
    url: str,
    base_params: dict,
    bypass_cache: bool = False,
):
    var_sets = [
        ALL_HOURLY_VARS,
        CORE_VARS + [v for v in UPPER_AIR_VARS if v not in {"boundary_layer_height", "cape"}],
        CORE_VARS + ["wind_speed_700hPa", "wind_direction_700hPa", "temperature_700hPa", "wind_speed_500hPa", "temperature_500hPa"],
        CORE_VARS,
    ]
    for idx, vset in enumerate(var_sets):
        params = {**base_params, "hourly": ",".join(vset)}
        try:
            return client.get_json(url, params=params, bypass_cache=bypass_cache)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 400 and idx + 1 < len(var_sets):
                print(
                    f"[{client.label}] 400 with {len(vset)} vars; retrying fallback set ({len(var_sets[idx + 1])} vars)...",
                    flush=True,
                )
                continue
            raise


def sync_historical_nwp(
    stations: list[dict],
    model_key: str,
    days_back: int = 365,
    chunk_days: int | None = None,
    out_path: str | None = None,
) -> pd.DataFrame:
    """Batched multi-station historical forecast sync (preserves full cached history, returns requested window)."""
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
            if "nwp_wspd_700" not in existing.columns:
                print(f"[{key.upper()}_HIST] Cached parquet missing upper-air columns; refreshing.", flush=True)
                existing = pd.DataFrame()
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
            base_params = {
                "latitude": lats,
                "longitude": lons,
                "start_date": cur.strftime("%Y-%m-%d"),
                "end_date": nxt.strftime("%Y-%m-%d"),
                "models": prof["api_model"],
                "wind_speed_unit": "mph",
                "temperature_unit": "fahrenheit",
                "timezone": "UTC",
            }
            print(
                f"[{key.upper()}_HIST] Batched fetch {len(stations)} stations "
                f"({cur.strftime('%Y-%m-%d')}..{nxt.strftime('%Y-%m-%d')})...",
                flush=True,
            )
            payload = _fetch_with_var_fallback(client, HIST_FORECAST_URL, base_params, bypass_cache=False)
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
    full = full[full["station_id"].isin(stids)].sort_values(["station_id", "hour_utc"]).reset_index(drop=True)
    # Persist full accumulated history so short 30-day syncs never truncate a 5-year cache
    full.to_parquet(out_file, index=False)

    sliced = full[full["hour_utc"] >= target_start].reset_index(drop=True)
    print(
        f"[{key.upper()}_HIST] Cached {len(full)} total rows (returning {len(sliced)} rows >= {target_start.date()}) "
        f"| net_calls={client.net_calls}, cache_hits={client.cache_hits}",
        flush=True,
    )
    return sliced


def fetch_live_nwp(stations: list[dict], model_key: str, past_days: int = 1) -> pd.DataFrame:
    """Single batched call for live forecast + past_days=1 with upper-air variables."""
    key = model_key.strip().lower()
    prof = MODEL_PROFILES[key]
    client = CachedClient(min_delay_s=1.0, timeout_s=60.0, label=f"{key.upper()}_LIVE")

    base_params = {
        "latitude": ",".join(str(s["lat"]) for s in stations),
        "longitude": ",".join(str(s["lon"]) for s in stations),
        "models": prof["api_model"],
        "past_days": int(past_days),
        "forecast_days": int(prof["forecast_days"]),
        "wind_speed_unit": "mph",
        "temperature_unit": "fahrenheit",
        "timezone": "UTC",
    }
    payload = _fetch_with_var_fallback(client, FORECAST_URL, base_params, bypass_cache=True)
    df = _parse_multi_location_payload(payload, stations, key)
    if df.empty:
        raise RuntimeError(f"No live forecast rows returned for {key}.")

    now_hr = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    lead_h = (df["hour_utc"] - now_hr).dt.total_seconds() / 3600.0
    df["forecast_lead_hours"] = lead_h.clip(-24.0, 120.0)
    print(f"[{key.upper()}_LIVE] Fetched {len(df)} hourly rows for {len(stations)} stations in 1 call.", flush=True)
    return df
