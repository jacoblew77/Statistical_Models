import os
from datetime import datetime, timedelta, timezone
import pandas as pd
from rate_limiter import CachedRateLimitedClient

SYNOPTIC_TS_URL = "https://api.synopticdata.com/v2/stations/timeseries"


def fetch_synoptic_chunk(
    client: CachedRateLimitedClient,
    token: str,
    stids: list[str],
    start_utc: datetime,
    end_utc: datetime,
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

    for st in payload.get("STATION", []):
        stid = st.get("STID")
        obs = st.get("OBSERVATIONS", {})
        times = obs.get("date_time", [])
        gusts = obs.get("wind_gust_set_1", [])
        speeds = obs.get("wind_speed_set_1", [])
        dirs = obs.get("wind_direction_set_1", [])
        temps = obs.get("air_temp_set_1", [])

        for i, dt_str in enumerate(times):
            rows.append({
                "station_id": stid,
                "time_utc": pd.to_datetime(dt_str, utc=True),
                "obs_gust_mph": gusts[i] if i < len(gusts) else None,
                "obs_speed_mph": speeds[i] if i < len(speeds) else None,
                "obs_dir_deg": dirs[i] if i < len(dirs) else None,
                "obs_temp_f": temps[i] if i < len(temps) else None,
            })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).dropna(subset=["time_utc"])
    df["hour_utc"] = df["time_utc"].dt.floor("h")
    hourly = (
        df.groupby(["station_id", "hour_utc"], as_index=False)
        .agg(
            peak_gust_mph=("obs_gust_mph", "max"),
            max_sustained_mph=("obs_speed_mph", "max"),
            mean_speed_mph=("obs_speed_mph", "mean"),
            wind_dir_deg=("obs_dir_deg", "mean"),
            temp_f=("obs_temp_f", "mean"),
        )
    )
    hourly["target_gust_mph"] = hourly["peak_gust_mph"].fillna(hourly["max_sustained_mph"])
    return hourly


def backfill_synoptic(
    stids: list[str],
    days: int = 30,
    chunk_days: int = 7,
    out_path: str = "data/obs_hourly.parquet",
):
    token = os.environ["SYNOPTIC_TOKEN"]
    client = CachedRateLimitedClient(min_delay_s=1.2)
    end_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_utc = end_utc - timedelta(days=days)

    parts = []
    cur = start_utc
    while cur < end_utc:
        nxt = min(cur + timedelta(days=chunk_days), end_utc)
        print(f"Fetching Synoptic {cur.date()} -> {nxt.date()}...")
        chunk = fetch_synoptic_chunk(client, token, stids, cur, nxt)
        if not chunk.empty:
            parts.append(chunk)
        cur = nxt

    if parts:
        full = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["station_id", "hour_utc"])
        full.to_parquet(out_path, index=False)
        print(f"Saved {len(full)} hourly station rows to {out_path}")
