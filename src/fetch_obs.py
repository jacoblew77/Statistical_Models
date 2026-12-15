import math
import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests

from progress import log_progress

SYNOPTIC_TIMESERIES_URL = "https://api.synopticdata.com/v2/stations/timeseries"


def _get_synoptic_token() -> str:
    token = os.environ.get("SYNOPTIC_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing SYNOPTIC_TOKEN environment variable.")
    return token


def _request_synoptic_json(params: dict, max_retries: int = 4) -> dict:
    delay = 2.0
    for attempt in range(max_retries):
        try:
            resp = requests.get(SYNOPTIC_TIMESERIES_URL, params=params, timeout=60)
            if resp.status_code in {429, 500, 502, 503, 504}:
                if attempt + 1 == max_retries:
                    resp.raise_for_status()
                print(
                    f"[OBS] HTTP {resp.status_code} on attempt {attempt + 1}/{max_retries}; sleeping {delay:.1f}s...",
                    flush=True,
                )
                time.sleep(delay)
                delay *= 2.0
                continue
            resp.raise_for_status()
            payload = resp.json()
            summary = payload.get("SUMMARY") or {}
            resp_code = int(summary.get("RESPONSE_CODE", 1))
            if resp_code not in {1, 2}:
                raise RuntimeError(f"Synoptic API error ({resp_code}): {summary.get('RESPONSE_MESSAGE')}")
            return payload
        except requests.RequestException as exc:
            if attempt + 1 == max_retries:
                raise RuntimeError(f"Synoptic request failed after {max_retries} attempts: {exc}") from exc
            print(f"[OBS] Network error ({exc}); retrying in {delay:.1f}s...", flush=True)
            time.sleep(delay)
            delay *= 2.0
    return {}


def _parse_synoptic_stations(payload: dict) -> pd.DataFrame:
    rows = []
    for st in payload.get("STATION") or []:
        sid = str(st.get("STID", "")).strip()
        obs = st.get("OBSERVATIONS") or {}
        dt_list = obs.get("date_time") or []
        if not sid or not dt_list:
            continue

        gust_key = next((k for k in obs if k.startswith("wind_gust_set_")), None)
        spd_key = next((k for k in obs if k.startswith("wind_speed_set_")), None)
        if not gust_key and not spd_key:
            continue

        n = len(dt_list)
        gusts = obs.get(gust_key, [None] * n) if gust_key else [None] * n
        spds = obs.get(spd_key, [None] * n) if spd_key else [None] * n

        df_st = pd.DataFrame(
            {
                "station_id": sid,
                "obs_time_utc": pd.to_datetime(dt_list, utc=True, errors="coerce"),
                "obs_gust_mph": pd.to_numeric(gusts, errors="coerce"),
                "obs_speed_mph": pd.to_numeric(spds, errors="coerce"),
            }
        )

        # Fix ASOS/AWOS censoring (e.g., KFLG omits wind_gust during calm/steady winds):
        # fill missing obs_gust_mph with concurrent obs_speed_mph, and enforce gust >= speed when both exist.
        fallback_mask = df_st["obs_gust_mph"].isna() & df_st["obs_speed_mph"].notna()
        df_st["_gust_from_speed"] = fallback_mask.astype(bool)
        if fallback_mask.any():
            df_st.loc[fallback_mask, "obs_gust_mph"] = df_st.loc[fallback_mask, "obs_speed_mph"]

        both = df_st["obs_gust_mph"].notna() & df_st["obs_speed_mph"].notna()
        if both.any():
            df_st.loc[both, "obs_gust_mph"] = np.maximum(
                df_st.loc[both, "obs_gust_mph"],
                df_st.loc[both, "obs_speed_mph"],
            )

        df_st = df_st.dropna(subset=["obs_time_utc", "obs_gust_mph"])
        rows.append(df_st)

    if not rows:
        return pd.DataFrame(
            columns=["station_id", "obs_time_utc", "hour_utc", "obs_gust_mph", "obs_speed_mph", "_gust_from_speed"]
        )

    out = (
        pd.concat(rows, ignore_index=True)
        .drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last")
        .sort_values(["station_id", "obs_time_utc"])
        .reset_index(drop=True)
    )
    out["hour_utc"] = out["obs_time_utc"].dt.floor("h")
    return out


def apply_stage1_obs_qc(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Stage 1 local-median & physical range QC on sub-hourly gusts:
      1. Hard physical bounds: [0, 125] mph.
      2. Isolated telemetry spike filter: single-report jump > +42 mph above centered 7-pt rolling median
         AND > 2.6x that rolling median.
      3. Isolated zero-dropout filter: single report <= 0.5 mph while centered 7-pt rolling median >= 18 mph.
    """
    if df.empty:
        return df, {"hard_bounds": 0, "isolated_spikes": 0, "zero_dropouts": 0}

    work = df.sort_values(["station_id", "obs_time_utc"]).copy()
    g = work["obs_gust_mph"].to_numpy(dtype=float)

    bad_bounds = (g < 0.0) | (g > 125.0)
    work = work.loc[~bad_bounds].copy()

    med7 = (
        work.groupby("station_id")["obs_gust_mph"]
        .transform(lambda s: s.rolling(7, center=True, min_periods=3).median())
        .fillna(work["obs_gust_mph"])
        .to_numpy(dtype=float)
    )
    g_clean = work["obs_gust_mph"].to_numpy(dtype=float)

    isolated_spike = (g_clean - med7 > 42.0) & (g_clean > 2.6 * np.maximum(med7, 5.0))
    zero_dropout = (g_clean <= 0.5) & (med7 >= 18.0)

    keep = ~(isolated_spike | zero_dropout)
    cleaned = work.loc[keep].reset_index(drop=True)
    stats = {
        "hard_bounds": int(np.sum(bad_bounds)),
        "isolated_spikes": int(np.sum(isolated_spike)),
        "zero_dropouts": int(np.sum(zero_dropout)),
    }
    return cleaned, stats


def fetch_historical_obs(
    station_ids: list[str],
    days_back: int = 365,
    chunk_days: int = 14,
    polite_delay_s: float = 0.5,
) -> pd.DataFrame:
    """Polite 14-day chunked Synoptic sub-hourly pull across stations with periodic progress bars."""
    token = _get_synoptic_token()
    now_utc = datetime.now(timezone.utc)
    days_clamped = max(1, int(days_back))
    chunk_clamped = max(1, int(chunk_days))
    start_utc = now_utc - timedelta(days=days_clamped)
    total_chunks = max(1, math.ceil(days_clamped / chunk_clamped))
    log_every = max(1, total_chunks // 6)

    frames = []
    cur = start_utc
    call_count = 0
    total_rows_raw = 0
    t0 = time.monotonic()

    while cur < now_utc:
        nxt = min(cur + timedelta(days=chunk_clamped), now_utc)
        params = {
            "token": token,
            "stid": ",".join(station_ids),
            "start": cur.strftime("%Y%m%d%H%M"),
            "end": nxt.strftime("%Y%m%d%H%M"),
            "vars": "wind_gust,wind_speed",
            "units": "english",
            "obtimezone": "UTC",
        }
        payload = _request_synoptic_json(params)
        call_count += 1
        part = _parse_synoptic_stations(payload)
        if not part.empty:
            frames.append(part)
            total_rows_raw += len(part)

        if call_count == 1 or call_count % log_every == 0 or nxt >= now_utc:
            log_progress(
                "OBS_HIST",
                call_count,
                total_chunks,
                t0,
                detail=f"{call_count}/{total_chunks} chunks | {total_rows_raw:,} rows",
            )

        cur = nxt
        if cur < now_utc:
            time.sleep(polite_delay_s)

    if not frames:
        raise RuntimeError("No sub-hourly observations returned from Synoptic.")

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last")
        .sort_values(["station_id", "obs_time_utc"])
        .reset_index(drop=True)
    )
    cleaned, qc_stats = apply_stage1_obs_qc(combined)
    elapsed = time.monotonic() - t0
    counts = cleaned.groupby("station_id")["obs_gust_mph"].count().to_dict()
    fallback_counts = {
        str(sid): int(cnt)
        for sid, cnt in cleaned.groupby("station_id")["_gust_from_speed"].sum().items()
    }
    cleaned = cleaned.drop(columns=["_gust_from_speed"], errors="ignore")
    print(
        f"[OBS] Pulled {len(cleaned):,} QC-cleaned sub-hourly rows ({days_clamped}d, {call_count} calls in {elapsed:.1f}s) "
        f"| counts={counts} | sustained_fallback={fallback_counts} | stage1_qc={qc_stats}",
        flush=True,
    )
    return cleaned


def fetch_recent_obs(station_ids: list[str], lookback_hours: int = 36) -> pd.DataFrame:
    """Single-call pull for recent sub-hourly observations to anchor live forecasts and chart dots."""
    token = _get_synoptic_token()
    params = {
        "token": token,
        "stid": ",".join(station_ids),
        "recent": int(max(1, lookback_hours) * 60),
        "vars": "wind_gust,wind_speed",
        "units": "english",
        "obtimezone": "UTC",
    }
    payload = _request_synoptic_json(params)
    raw = _parse_synoptic_stations(payload)
    cleaned, qc_stats = apply_stage1_obs_qc(raw)
    counts = cleaned.groupby("station_id")["obs_gust_mph"].count().to_dict() if not cleaned.empty else {}
    fallback_counts = (
        {str(sid): int(cnt) for sid, cnt in cleaned.groupby("station_id")["_gust_from_speed"].sum().items()}
        if not cleaned.empty
        else {}
    )
    cleaned = cleaned.drop(columns=["_gust_from_speed"], errors="ignore")
    print(
        f"[OBS_LIVE] Pulled {len(cleaned):,} recent obs rows ({lookback_hours}h) "
        f"| counts={counts} | sustained_fallback={fallback_counts} | qc={qc_stats}",
        flush=True,
    )
    return cleaned