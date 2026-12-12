import json
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from rate_limiter import CachedRateLimitedClient

SYNOPTIC_TS_URL = "https://api.synopticdata.com/v2/stations/timeseries"


def _load_station_network_map(stations_path: str = "config/stations.json") -> dict[str, str]:
    if not os.path.exists(stations_path):
        return {}
    try:
        stations = json.load(open(stations_path, encoding="utf-8"))
        return {
            str(s["id"]).upper(): str(s.get("network") or "OTHER").strip().upper()
            for s in stations
            if s.get("id")
        }
    except Exception:
        return {}


def fetch_synoptic_chunk(
    client: CachedRateLimitedClient,
    token: str,
    stids: list[str],
    start_utc: datetime,
    end_utc: datetime,
    network_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    params = {
        "token": token,
        "stid": ",".join(stids),
        "start": start_utc.strftime("%Y%m%d%H%M"),
        "end": end_utc.strftime("%Y%m%d%H%M"),
        "vars": "wind_speed,wind_gust,wind_direction,air_temp,pressure",
        "obtimezone": "UTC",
        "units": "english",
    }
    payload = client.get_json(SYNOPTIC_TS_URL, params=params)
    rows = []
    net_lookup = network_map or {}

    for st in payload.get("STATION", []):
        stid = str(st.get("STID") or "").strip().upper()
        meta_net = str(st.get("MNET_ID") or st.get("NETWORK") or "").strip().upper()
        network = net_lookup.get(stid) or meta_net or "OTHER"

        obs = st.get("OBSERVATIONS", {})
        times = obs.get("date_time", [])
        gusts = obs.get("wind_gust_set_1", [])
        speeds = obs.get("wind_speed_set_1", [])
        dirs = obs.get("wind_direction_set_1", [])
        temps = obs.get("air_temp_set_1", [])

        for i, dt_str in enumerate(times):
            g_val = gusts[i] if i < len(gusts) else None
            s_val = speeds[i] if i < len(speeds) else None
            rows.append({
                "station_id": stid,
                "network": network,
                "time_utc": pd.to_datetime(dt_str, utc=True, errors="coerce"),
                "obs_gust_mph": pd.to_numeric(g_val, errors="coerce"),
                "obs_speed_mph": pd.to_numeric(s_val, errors="coerce"),
                "obs_dir_deg": pd.to_numeric(dirs[i] if i < len(dirs) else np.nan, errors="coerce"),
                "obs_temp_f": pd.to_numeric(temps[i] if i < len(temps) else np.nan, errors="coerce"),
            })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).dropna(subset=["time_utc"])
    df["hour_utc"] = df["time_utc"].dt.floor("h")
    df["has_raw_gust"] = df["obs_gust_mph"].notna().astype(float)

    hourly = (
        df.groupby(["station_id", "network", "hour_utc"], as_index=False)
        .agg(
            peak_gust_mph=("obs_gust_mph", "max"),
            max_sustained_mph=("obs_speed_mph", "max"),
            mean_speed_mph=("obs_speed_mph", "mean"),
            wind_dir_deg=("obs_dir_deg", "mean"),
            temp_f=("obs_temp_f", "mean"),
            obs_sample_count=("time_utc", "count"),
            obs_has_gust_flag=("has_raw_gust", "max"),
        )
    )
    hourly["target_gust_mph"] = hourly["peak_gust_mph"].fillna(hourly["max_sustained_mph"])
    return hourly


def backfill_synoptic(
    stids: list[str],
    days: int = 30,
    chunk_days: int = 7,
    out_path: str = "data/obs_hourly.parquet",
    stations_path: str = "config/stations.json",
):
    token = os.environ["SYNOPTIC_TOKEN"]
    client = CachedRateLimitedClient(min_delay_s=1.2)
    network_map = _load_station_network_map(stations_path)
    end_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_utc = end_utc - timedelta(days=days)

    parts = []
    cur = start_utc
    while cur < end_utc:
        nxt = min(cur + timedelta(days=chunk_days), end_utc)
        print(f"Fetching Synoptic {cur.date()} -> {nxt.date()}...")
        chunk = fetch_synoptic_chunk(client, token, stids, cur, nxt, network_map=network_map)
        if not chunk.empty:
            parts.append(chunk)
        cur = nxt

    if parts:
        Path_parent = os.path.dirname(out_path)
        if Path_parent:
            os.makedirs(Path_parent, exist_ok=True)
        full = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["station_id", "hour_utc"])
        full.to_parquet(out_path, index=False)
        print(f"Saved {len(full)} hourly station rows to {out_path}")
