import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from http_client import CachedClient

SYNOPTIC_TS_URL = "https://api.synopticdata.com/v2/stations/timeseries"


def _extract_array(obs_block: dict, prefix: str) -> list:
    if not isinstance(obs_block, dict):
        return []
    keys = [k for k in obs_block if prefix in str(k).lower() and isinstance(obs_block[k], list)]
    keys.sort(key=lambda k: (0 if str(k).lower().startswith(f"{prefix}_set_1") else 1, str(k)))
    for k in keys:
        arr = obs_block.get(k) or []
        if any(v is not None for v in arr):
            return arr
    return []


def clean_subhourly_outliers(df: pd.DataFrame, label: str = "QC") -> pd.DataFrame:
    """Remove isolated high spikes and low dropouts using a centered 5-point local median."""
    if df.empty:
        return df

    work = df.sort_values(["station_id", "obs_time_utc"]).reset_index(drop=True).copy()
    keep_mask = np.ones(len(work), dtype=bool)
    high_dropped = 0
    low_dropped = 0

    for sid, grp in work.groupby("station_id", sort=False):
        idx = grp.index.to_numpy()
        g = grp["obs_gust_mph"].to_numpy(dtype=float)
        t_sec = grp["obs_time_utc"].astype("int64").to_numpy() / 1e9

        if len(g) < 3:
            continue

        local_med = (
            pd.Series(g)
            .rolling(window=5, center=True, min_periods=3)
            .median()
            .to_numpy(dtype=float)
        )

        # Only apply temporal spike/dropout checks when neighbors are reasonably close (<= 60 min)
        dt_prev = np.r_[np.inf, np.diff(t_sec)]
        dt_next = np.r_[np.diff(t_sec), np.inf]
        has_close_neighbor = np.minimum(dt_prev, dt_next) <= 3600.0

        high_spike = (
            has_close_neighbor
            & (g >= 45.0)
            & ((g - local_med) > np.maximum(25.0, 0.85 * local_med))
        )
        low_dropout = (
            has_close_neighbor
            & (local_med >= 20.0)
            & ((local_med - g) > np.maximum(18.0, 0.65 * local_med))
        )

        bad = high_spike | low_dropout
        if np.any(bad):
            keep_mask[idx[bad]] = False
            high_dropped += int(np.sum(high_spike))
            low_dropped += int(np.sum(low_dropout))

    if high_dropped or low_dropped:
        print(
            f"[{label}] Removed {high_dropped} high spikes and {low_dropped} low dropouts "
            f"(kept {int(np.sum(keep_mask))}/{len(work)} rows)",
            flush=True,
        )
    return work.loc[keep_mask].reset_index(drop=True)


def _parse_synoptic_payload(payload: dict, valid_stids: set[str]) -> pd.DataFrame:
    rows = []
    for st in payload.get("STATION") or []:
        sid = str(st.get("STID") or "").strip().upper()
        if sid not in valid_stids:
            continue
        obs = st.get("OBSERVATIONS") or {}
        times = obs.get("date_time") or []
        gusts = _extract_array(obs, "wind_gust")
        speeds = _extract_array(obs, "wind_speed")

        for i, t_str in enumerate(times):
            g_raw = gusts[i] if i < len(gusts) else None
            s_raw = speeds[i] if i < len(speeds) else None

            s_val = np.nan
            if s_raw is not None:
                try:
                    tmp = float(s_raw)
                    if 0.0 <= tmp <= 120.0:
                        s_val = tmp
                except (TypeError, ValueError):
                    pass

            has_explicit_gust = 0.0
            g_val = np.nan
            if g_raw is not None:
                try:
                    tmp = float(g_raw)
                    if 0.0 <= tmp <= 135.0:
                        g_val = tmp
                        has_explicit_gust = 1.0
                except (TypeError, ValueError):
                    pass

            effective_gust = g_val if not np.isnan(g_val) else s_val
            if np.isnan(effective_gust):
                continue

            # Clamp impossible gust < sustained speed - 2 mph
            if not np.isnan(s_val) and effective_gust < s_val - 2.0:
                effective_gust = s_val

            rows.append(
                {
                    "station_id": sid,
                    "obs_time_utc": t_str,
                    "obs_gust_mph": round(float(effective_gust), 2),
                    "obs_speed_mph": round(float(s_val), 2) if not np.isnan(s_val) else np.nan,
                    "has_explicit_gust": has_explicit_gust,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["station_id", "obs_time_utc", "hour_utc", "obs_gust_mph", "obs_speed_mph", "has_explicit_gust"]
        )

    df = pd.DataFrame(rows)
    df["obs_time_utc"] = pd.to_datetime(df["obs_time_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["obs_time_utc"]).copy()
    df["hour_utc"] = df["obs_time_utc"].dt.floor("h")
    return df.drop_duplicates(subset=["station_id", "obs_time_utc"]).sort_values(["station_id", "obs_time_utc"])


def fetch_subhourly_chunk(
    client: CachedClient,
    token: str,
    stids: list[str],
    start_utc: datetime,
    end_utc: datetime,
    bypass_cache: bool = False,
) -> pd.DataFrame:
    params = {
        "token": token,
        "stid": ",".join(stids),
        "start": start_utc.strftime("%Y%m%d%H%M"),
        "end": end_utc.strftime("%Y%m%d%H%M"),
        "vars": "wind_gust,wind_speed",
        "units": "english,speed|mph",
        "obtimezone": "UTC",
        "hfmetars": "1",
        "output": "json",
    }
    payload = client.get_json(SYNOPTIC_TS_URL, params=params, bypass_cache=bypass_cache)
    return _parse_synoptic_payload(payload, {s.upper() for s in stids})


def sync_subhourly_obs(
    stids: list[str],
    days: int = 365,
    chunk_days: int = 14,
    out_path: str = "data/obs_subhourly.parquet",
) -> pd.DataFrame:
    """Incrementally backfill native sub-hourly gust observations to Parquet with outlier QC."""
    token = (os.environ.get("SYNOPTIC_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("SYNOPTIC_TOKEN environment variable is required.")

    client = CachedClient(min_delay_s=1.0, label="SYNOPTIC")
    end_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    target_start = end_utc - timedelta(days=max(1, int(days)))
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    existing = pd.DataFrame()
    if out_file.exists():
        try:
            existing = pd.read_parquet(out_file)
            existing["obs_time_utc"] = pd.to_datetime(existing["obs_time_utc"], utc=True, errors="coerce")
            existing["hour_utc"] = pd.to_datetime(existing["hour_utc"], utc=True, errors="coerce")
        except Exception:
            existing = pd.DataFrame()

    existing_sids = set(existing["station_id"].unique()) if not existing.empty else set()
    missing_sids = set(s.upper() for s in stids) - existing_sids

    if not existing.empty and not missing_sids:
        have_min = existing["obs_time_utc"].min()
        have_max = existing["obs_time_utc"].max()
        fetch_ranges = []
        if have_min > target_start + timedelta(days=2):
            fetch_ranges.append((target_start, have_min.to_pydatetime()))
        tail_start = max(target_start, (have_max - timedelta(hours=6)).to_pydatetime())
        if tail_start < end_utc:
            fetch_ranges.append((tail_start, end_utc))
    else:
        fetch_ranges = [(target_start, end_utc)]

    parts = [existing] if not existing.empty else []
    for rng_start, rng_end in fetch_ranges:
        cur = rng_start
        while cur < rng_end:
            nxt = min(cur + timedelta(days=chunk_days), rng_end)
            is_recent = (end_utc - nxt) < timedelta(days=2)
            print(f"[SYNOPTIC] Fetching sub-hourly {cur.date()} -> {nxt.date()}...", flush=True)
            chunk = fetch_subhourly_chunk(client, token, stids, cur, nxt, bypass_cache=is_recent)
            if not chunk.empty:
                parts.append(chunk)
            cur = nxt

    if not parts:
        raise RuntimeError("No Synoptic sub-hourly observations retrieved.")

    full = (
        pd.concat(parts, ignore_index=True)
        .dropna(subset=["obs_time_utc"])
        .drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last")
    )
    full = full[full["station_id"].isin({s.upper() for s in stids})]
    full = full[full["obs_time_utc"] >= target_start]
    full = clean_subhourly_outliers(full, label="SYNOPTIC_QC")
    full.to_parquet(out_file, index=False)
    print(
        f"[SYNOPTIC] Saved {len(full)} cleaned sub-hourly rows to {out_file} "
        f"(net_calls={client.net_calls}, cache_hits={client.cache_hits})",
        flush=True,
    )
    return full


def fetch_recent_subhourly(stids: list[str], lookback_hours: int = 24) -> pd.DataFrame:
    """Single-call live fetch of the last `lookback_hours` of native sub-hourly gusts with outlier QC."""
    token = (os.environ.get("SYNOPTIC_TOKEN") or "").strip()
    if not token:
        return pd.DataFrame()
    client = CachedClient(min_delay_s=0.5, label="SYNOPTIC_LIVE")
    end_utc = datetime.now(timezone.utc)
    start_utc = end_utc - timedelta(hours=max(1, int(lookback_hours)))
    df = fetch_subhourly_chunk(client, token, stids, start_utc, end_utc, bypass_cache=True)
    df = clean_subhourly_outliers(df, label="SYNOPTIC_LIVE_QC")
    counts = df.groupby("station_id").size().to_dict() if not df.empty else {}
    print(f"[SYNOPTIC_LIVE] Fetched {len(df)} cleaned native obs points over {lookback_hours}h: {counts}", flush=True)
    return df
